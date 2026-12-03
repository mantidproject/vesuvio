import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
from mantid.simpleapi import AnalysisDataService, CreateWorkspace, GroupWorkspaces, RenameWorkspace, SaveNexus, mtd

from mvesuvio.default_config.experiment_template.fitting_models import _gauss
from mvesuvio.default_config.experiment_template.run_fitting import ForwardFittingInputs, run_y_space_reduction_and_fit
from mvesuvio.default_config.experiment_template.run_fse_correction import (
    BackwardFSEFittingInputs,
    ForwardFSEFittingInputs,
    run_fse_correction,
    run_fse_correction_for_inputs,
    run_fse_fitting,
)
from mvesuvio.default_config.experiment_template.run_reduction import ForwardAnalysisInputs
from mvesuvio.globals import WORKSPACE_FSE_SUFFIX, FSEFitWith
from mvesuvio.util import fitting_helpers, general_helpers, reduction_helpers
from mvesuvio.util.files_manager import FilesManager
from mvesuvio.util.global_fit_builder import FSE_INTENSITY_PARAMETER, GlobalFitWithFSEBuilder
from mvesuvio.util.model_manager import ModelManager


class TestFittingInputsRoundTrip(unittest.TestCase):
    def setUp(self):
        self.output_dir = tempfile.TemporaryDirectory()
        FilesManager.set_experiment_dir(self.output_dir.name)
        AnalysisDataService.clear()

    def tearDown(self):
        AnalysisDataService.clear()
        FilesManager.reset_experiment_dir()
        self.output_dir.cleanup()

    def test_fse_fitting_inputs_expose_overridable_routine_and_fse_settings(self):
        expected_settings = {
            "run_this_fitting_type",
            "fitting_model",
            "fit_fse_with",
            "initial_fse_width",
            "tie_fse_width_to_model_param",
        }
        for fitting_inputs in (BackwardFSEFittingInputs, ForwardFSEFittingInputs):
            self.assertEqual(
                {key for key in vars(fitting_inputs) if not key.startswith("__")},
                expected_settings,
            )
            with (
                patch.object(fitting_inputs, "run_this_fitting_type", True),
                patch.object(fitting_inputs, "fitting_model", "CUSTOM_MODEL"),
                patch.object(fitting_inputs, "fit_fse_with", FSEFitWith.FREE_UNSHARED),
                patch.object(fitting_inputs, "initial_fse_width", 7.5),
                patch.object(fitting_inputs, "tie_fse_width_to_model_param", "custom_width"),
            ):
                self.assertTrue(fitting_inputs.run_this_fitting_type)
                self.assertEqual(fitting_inputs.fitting_model, "CUSTOM_MODEL")
                self.assertEqual(fitting_inputs.fit_fse_with, FSEFitWith.FREE_UNSHARED)
                self.assertEqual(fitting_inputs.initial_fse_width, 7.5)
                self.assertEqual(fitting_inputs.tie_fse_width_to_model_param, "custom_width")

    def test_fse_fit_modes_configure_width_as_selected(self):
        x = np.tile(np.linspace(-10, 10, 21), (2, 1))
        y = np.ones_like(x)
        errors = np.ones_like(x)
        ws_joy = Mock()
        ws_joy.name.return_value = "test_joy"
        ws_resolution = Mock()
        ws_q = Mock()
        ws_q.extractY.return_value = y
        ws_fse = Mock()

        for fit_with in FSEFitWith:
            expected_suffix = {
                FSEFitWith.FREE_SHARED: "free_shared",
                FSEFitWith.FREE_UNSHARED: "free_unshared",
                FSEFitWith.TIED_TO_MODEL: "tied",
            }[fit_with]
            self.assertEqual(WORKSPACE_FSE_SUFFIX[fit_with], expected_suffix)

            class FittingInputs(ForwardFSEFittingInputs):
                fitting_model = "GAUSS"
                fit_fse_with = fit_with
                initial_fse_width = 1.0
                tie_fse_width_to_model_param = "sigma"

            with (
                patch(
                    "mvesuvio.default_config.experiment_template.run_fse_correction.extractWS",
                    side_effect=[(x, y, errors), (x, y, errors)],
                ),
                patch(
                    "mvesuvio.default_config.experiment_template.run_fse_correction.minimize",
                    side_effect=lambda _, parameters, **kwargs: SimpleNamespace(x=parameters, success=True),
                ),
                patch(
                    "mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_fit_results",
                    return_value=(None, None, ws_fse),
                ) as save_results,
                patch("mvesuvio.default_config.experiment_template.run_fse_correction.subtract_fse_contribution") as subtract_fse,
                patch(
                    "mvesuvio.default_config.experiment_template.run_fse_correction.fitting_helpers.create_table_for_fse_fit_parameters"
                ) as create_parameter_table,
            ):
                builder, _ = run_fse_fitting(ws_resolution, ws_joy, ws_q, FittingInputs, "test_corr_joy")

            self.assertIsInstance(builder, GlobalFitWithFSEBuilder)
            save_results.assert_called_once()
            self.assertEqual(save_results.call_args.args[3], fit_with)
            subtract_fse.assert_called_once_with(ws_joy, ws_fse, "test_corr_joy", fit_with)
            create_parameter_table.assert_called_once()
            self.assertEqual(create_parameter_table.call_args.args[0], f"test_joy_{expected_suffix}")
            if fit_with is FSEFitWith.FREE_SHARED:
                self.assertIn(FSE_INTENSITY_PARAMETER, builder.parameter_names)
                self.assertNotIn(f"{FSE_INTENSITY_PARAMETER}0", builder.parameter_names)
            elif fit_with is FSEFitWith.FREE_UNSHARED:
                self.assertIn(f"{FSE_INTENSITY_PARAMETER}0", builder.parameter_names)
                self.assertNotIn(FSE_INTENSITY_PARAMETER, builder.parameter_names)
            else:
                self.assertEqual(builder.model_width_parameter, "sigma")
                self.assertNotIn(FSE_INTENSITY_PARAMETER, builder.parameter_names)
            table_args = create_parameter_table.call_args.args
            width_names = [name for name in table_args[1] if name.startswith("fse_width")]
            expected_width_names = {
                FSEFitWith.FREE_SHARED: ["fse_width"],
                FSEFitWith.FREE_UNSHARED: ["fse_width0", "fse_width1"],
                FSEFitWith.TIED_TO_MODEL: [],
            }
            self.assertEqual(width_names, expected_width_names[fit_with])

    def test_failed_fse_fit_does_not_publish_or_save_results(self):
        x = np.ones((1, 3))
        ws_joy = Mock()
        ws_joy.name.return_value = "candidate_joy"
        ws_q = Mock()
        ws_q.extractY.return_value = x
        workspaces = {
            "candidate_ws_resolution": Mock(),
            "candidate_joy": ws_joy,
            "candidate_q": ws_q,
            "candidate_corr_joy": Mock(),
        }
        builder = Mock()
        builder.valid = np.ones_like(x, dtype=bool)
        builder.cost_function.return_value = 1.0
        builder.reporting_parameters.return_value = ([], [], [])
        result = SimpleNamespace(x=np.array([1.0]), success=False, message="Iteration limit reached")

        with (
            patch("mvesuvio.util.general_helpers.get_workspace_name_candidates", return_value=["candidate"]),
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.AnalysisDataService",
                Mock(doesExist=workspaces.__contains__),
            ),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.mtd", workspaces),
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.extractWS",
                side_effect=[(x, x, x), (x, x, x)],
            ),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.GlobalFitWithFSEBuilder", return_value=builder),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.minimize", return_value=result),
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.fitting_helpers.create_table_for_fse_fit_parameters"
            ) as create_table,
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_fit_results",
                return_value=(None, None, Mock()),
            ) as save_results,
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.subtract_fse_contribution") as subtract,
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_corrected_outputs") as save_corrected,
            self.assertRaisesRegex(RuntimeError, "Iteration limit reached"),
        ):
            run_fse_correction_for_inputs(ForwardFSEFittingInputs)

        builder.parameter_covariance.assert_not_called()
        builder.reporting_parameters.assert_not_called()
        create_table.assert_not_called()
        save_results.assert_not_called()
        subtract.assert_not_called()
        save_corrected.assert_not_called()

    def test_fse_fit_converges_with_large_weighted_cost(self):
        x = np.tile(np.linspace(-25, 25, 100), (3, 1))
        resolution = np.exp(-(x**2) / 8) / np.sqrt(8 * np.pi)
        errors = np.full_like(x, 0.001)
        q = np.full_like(x, 50.0)

        reference = GlobalFitWithFSEBuilder(
            x,
            np.ones_like(x),
            errors,
            resolution,
            _gauss,
            {"A": 1, "x0": 0, "sigma": 5},
            ("sigma",),
            q=q,
            model_width_parameter="sigma",
            VECTORISED=True,
        )
        parameters = reference.initial_vector()
        parameters[0] = 4.6
        parameters[4:7] = [0.8, 1.05, 1.2]
        parameters[7:] = [-0.2, 0.3, 0.5]
        y = reference.convolved_model(parameters) + np.random.default_rng(1).normal(0, 0.001, x.shape)
        ws_joy = Mock()
        ws_joy.name.return_value = "test_joy"
        ws_q = Mock()
        ws_q.extractY.return_value = q
        ws_fse = Mock()

        with (
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.extractWS",
                side_effect=[(x, y, errors), (x, resolution, errors)],
            ),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_fit_results", return_value=(None, None, ws_fse)),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.subtract_fse_contribution"),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.fitting_helpers.create_table_for_fse_fit_parameters"),
        ):
            builder, result = run_fse_fitting(Mock(), ws_joy, ws_q, ForwardFSEFittingInputs, "test_corr_joy")

        self.assertTrue(result.success, result.message)
        self.assertLess(builder.cost_function(result.x), 300)
        self.assertGreaterEqual(builder.constraint_function(result.x).min(), -1e-8)
        self.assertAlmostEqual(result.fun, builder.cost_function(result.x))
        self.assertAlmostEqual(result.x[0], 4.6, delta=0.1)

    def test_fse_fitting_respects_registered_vectorisation(self):
        x = np.tile(np.linspace(-10, 10, 21), (2, 1))
        resolution = np.exp(-(x**2))
        errors = np.ones_like(x)
        ws_joy = Mock()
        ws_joy.name.return_value = "test_joy"
        ws_q = Mock()
        ws_q.extractY.return_value = np.ones_like(x)
        ws_fse = Mock()

        def make_model(vectorised):
            def model(x, A, sigma):
                self.assertEqual(x.ndim, 2 if vectorised else 1)
                if vectorised:
                    x = x - 0 * x[:, 0:1]
                return A * np.exp(-((x / sigma) ** 2))

            return model

        for vectorised in (False, True):
            with self.subTest(vectorised=vectorised):
                model = make_model(vectorised)
                manager = ModelManager()
                manager.subscribe("custom", model, {"A": 1.0, "sigma": 2.0}, ("sigma",), VECTORISED=vectorised)
                expected_builder = GlobalFitWithFSEBuilder(
                    x,
                    errors,
                    errors,
                    resolution,
                    model,
                    {"A": 1.0, "sigma": 2.0},
                    ("sigma",),
                    q=np.ones_like(x),
                    model_width_parameter="sigma",
                    VECTORISED=vectorised,
                )
                y = expected_builder.convolved_model(expected_builder.initial_vector()) + 1

                class FittingInputs(ForwardFSEFittingInputs):
                    fitting_model = "custom"
                    fit_fse_with = FSEFitWith.TIED_TO_MODEL
                    tie_fse_width_to_model_param = "sigma"

                with (
                    patch("mvesuvio.default_config.experiment_template.run_fse_correction.model_manager", manager),
                    patch(
                        "mvesuvio.default_config.experiment_template.run_fse_correction.extractWS",
                        side_effect=[(x, y, errors), (x, resolution, errors)],
                    ),
                    patch(
                        "mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_fit_results",
                        return_value=(None, None, ws_fse),
                    ),
                    patch("mvesuvio.default_config.experiment_template.run_fse_correction.subtract_fse_contribution") as subtract_fse,
                    patch(
                        "mvesuvio.default_config.experiment_template.run_fse_correction.fitting_helpers.create_table_for_fse_fit_parameters"
                    ),
                ):
                    builder, result = run_fse_fitting(Mock(), ws_joy, ws_q, FittingInputs, "test_corr_joy")

                self.assertEqual(builder.VECTORISED, vectorised)
                self.assertTrue(result.success, result.message)
                np.testing.assert_allclose(builder.convolved_model(result.x), y, atol=1e-5)
                self.assertEqual(builder.fse_contribution(result.x).shape, x.shape)
                subtract_fse.assert_called_once_with(ws_joy, ws_fse, "test_corr_joy", FSEFitWith.TIED_TO_MODEL)

    @staticmethod
    def _create_resolution_workspace(output_workspace):
        data_x = [(-25 + 0.5 * i) for i in range(101)]
        data_y = [1.0] * 100
        data_e = [1.0] * 100
        return CreateWorkspace(
            DataX=data_x,
            DataY=data_y,
            DataE=data_e,
            NSpec=1,
            UnitX="TOF",
            OutputWorkspace=output_workspace,
        )

    @staticmethod
    def _mock_calculate_resolution(mass, ws, rebin_range):
        fitting_helpers.VesuvioResolution(
            Workspace=ws,
            WorkspaceIndex=0,
            Mass=mass,
            OutputWorkspaceYSpace="tmp",
        )
        return TestFittingInputsRoundTrip._create_resolution_workspace(f"{ws.name()}_resolution")

    def test_save_and_load_fitting_inputs_round_trip(self):
        ws = CreateWorkspace(DataX=[0, 1, 2], DataY=[1, 2, 3], DataE=[1, 1, 1], NSpec=1, UnitX="TOF")
        ws_name = "front_0"
        RenameWorkspace(ws, ws_name)

        ncp_a = CreateWorkspace(DataX=[0, 1, 2], DataY=[1, 2, 3], DataE=[1, 1, 1], NSpec=1, UnitX="TOF")
        RenameWorkspace(ncp_a, f"{ws_name}_1.0079_ncp")

        ncp_b = CreateWorkspace(DataX=[0, 1, 2], DataY=[4, 5, 6], DataE=[1, 1, 1], NSpec=1, UnitX="TOF")
        RenameWorkspace(ncp_b, f"{ws_name}_12_ncp")

        ws_total = ncp_a + ncp_b
        RenameWorkspace(ws_total, f"{ws_name}_total_ncp")

        GroupWorkspaces(
            [f"{ws_name}_1.0079_ncp", f"{ws_name}_12_ncp", f"{ws_name}_total_ncp"],
            OutputWorkspace=f"{ws_name}_ncp_group",
        )

        ForwardAnalysisInputs.run_this_scattering_type = True
        ForwardAnalysisInputs.name_of_subtracted_workspace = "front"
        ForwardAnalysisInputs.overwrite_analysis_input_workspace = ""
        ForwardAnalysisInputs.number_of_iterations_for_corrections = 0
        ForwardAnalysisInputs.subtract_calculated_fse_from_data = False
        ForwardAnalysisInputs.do_symmetrisation = False

        def fake_y_space_reduction(ws_data, ws_ncp, lightest_mass, inputs):
            self.assertEqual(lightest_mass, 1.0079)
            joy = CreateWorkspace(
                DataX=[0, 1, 2], DataY=[1, 2, 3], DataE=[1, 1, 1], NSpec=1, UnitX="TOF", OutputWorkspace=f"{ws_data.name()}_joy"
            )
            joy_avg = CreateWorkspace(
                DataX=[0, 1, 2], DataY=[1, 2, 3], DataE=[1, 1, 1], NSpec=1, UnitX="TOF", OutputWorkspace=f"{ws_data.name()}_joy_avg"
            )
            q = CreateWorkspace(
                DataX=[0, 1, 2], DataY=[1, 2, 3], DataE=[1, 1, 1], NSpec=1, UnitX="TOF", OutputWorkspace=f"{ws_data.name()}_q_rebin"
            )
            return joy, joy_avg, q

        with (
            patch("mvesuvio.util.fitting_helpers.calculate_resolution", side_effect=self._mock_calculate_resolution),
            patch("mvesuvio.util.fitting_helpers.VesuvioResolution") as resolution_mock,
            patch.object(reduction_helpers, "y_space_reduction", side_effect=fake_y_space_reduction),
        ):
            reduction_helpers.save_fitting_input_workspaces(ForwardAnalysisInputs)

        resolution_mock.assert_called_once()
        self.assertEqual(resolution_mock.call_args.kwargs["Workspace"].name(), ws_name)

        AnalysisDataService.clear()
        self.assertFalse((FilesManager.get_experiment_dir() / "fitting_inputs").exists())
        self.assertFalse((FilesManager.get_experiment_dir() / "fse_correction_inputs").exists())
        reduction_outputs = FilesManager.get_reduction_outputs_dir()
        self.assertTrue((reduction_outputs / f"{ws_name}_ws_resolution.nxs").exists())
        self.assertTrue((reduction_outputs / f"{ws_name}_joy.nxs").exists())
        self.assertTrue((reduction_outputs / f"{ws_name}_joy_avg.nxs").exists())
        self.assertTrue((reduction_outputs / f"{ws_name}_q.nxs").exists())
        (reduction_outputs / f"{ws_name}.nxs").write_text("not a derived workspace")

        general_helpers.load_saved_fitting_input_workspaces(
            FilesManager.get_fse_correction_outputs_dir(),
            ("ws_resolution", "joy", "joy_avg"),
        )

        self.assertFalse(AnalysisDataService.doesExist(f"{ws_name}_ws_resolution"))
        self.assertFalse(AnalysisDataService.doesExist(f"{ws_name}_joy"))
        self.assertFalse(AnalysisDataService.doesExist(f"{ws_name}_joy_avg"))
        self.assertFalse(AnalysisDataService.doesExist(f"{ws_name}_q"))

        AnalysisDataService.clear()
        fse_workspace_names = []
        fse_joy_values = []
        with patch("mvesuvio.default_config.experiment_template.run_fse_correction.run_fse_fitting") as fse_fitting:

            def create_corrected_joy(ws_resolution, ws_joy, ws_q, _, output_workspace):
                fse_workspace_names.append((ws_resolution.name(), ws_joy.name(), ws_q.name()))
                fse_joy_values.append(ws_joy.extractY().copy())
                self.assertTrue(AnalysisDataService.doesExist(f"{ws_name}_joy_avg"))
                np.testing.assert_array_equal(mtd[f"{ws_name}_joy_avg"].extractY(), [[1, 2, 3]])
                self.assertEqual(output_workspace, f"{ws_name}_corr_joy")
                CreateWorkspace(
                    DataX=[0, 1, 2],
                    DataY=[9, 8, 7],
                    DataE=[1, 1, 1],
                    NSpec=1,
                    UnitX="TOF",
                    OutputWorkspace=output_workspace,
                )

            fse_fitting.side_effect = create_corrected_joy
            run_fse_correction(configure_with_main=False)
            run_fse_correction(configure_with_main=False)

        output_directory = FilesManager.get_fse_correction_outputs_dir() / ws_name
        self.assertEqual(
            {path.name for path in output_directory.glob("*.nxs")},
            {f"{ws_name}_corr_ws_resolution.nxs", f"{ws_name}_corr_joy.nxs", f"{ws_name}_corr_joy_avg.nxs"},
        )
        self.assertEqual(fse_fitting.call_count, 2)
        self.assertEqual(fse_workspace_names, [(f"{ws_name}_ws_resolution", f"{ws_name}_joy", f"{ws_name}_q")] * 2)
        for values in fse_joy_values:
            np.testing.assert_array_equal(values, [[1, 2, 3]])

        np.testing.assert_array_equal(mtd[f"{ws_name}_joy"].extractY(), [[1, 2, 3]])
        np.testing.assert_array_equal(mtd[f"{ws_name}_joy_avg"].extractY(), [[1, 2, 3]])
        self.assertFalse(AnalysisDataService.doesExist(f"{ws_name}_joy_tied_fse_corrected"))
        self.assertTrue(AnalysisDataService.doesExist(f"{ws_name}_corr_ws_resolution"))
        np.testing.assert_array_equal(mtd[f"{ws_name}_corr_joy"].extractY(), [[9, 8, 7]])
        np.testing.assert_array_equal(mtd[f"{ws_name}_corr_ws_resolution"].extractY(), mtd[f"{ws_name}_ws_resolution"].extractY())
        AnalysisDataService.clear()
        self.assertTrue(
            general_helpers.load_saved_fitting_input_workspaces(
                output_directory,
                ("ws_resolution", "joy", "joy_avg"),
            ),
        )
        self.assertFalse(AnalysisDataService.doesExist(f"{ws_name}_ws_resolution"))
        self.assertFalse(AnalysisDataService.doesExist(f"{ws_name}_joy"))
        self.assertFalse(AnalysisDataService.doesExist(f"{ws_name}_joy_avg"))
        self.assertTrue(AnalysisDataService.doesExist(f"{ws_name}_corr_ws_resolution"))
        self.assertTrue(AnalysisDataService.doesExist(f"{ws_name}_corr_joy"))
        self.assertTrue(AnalysisDataService.doesExist(f"{ws_name}_corr_joy_avg"))
        np.testing.assert_array_equal(mtd[f"{ws_name}_corr_joy"].extractY(), [[9, 8, 7]])
        np.testing.assert_array_equal(mtd[f"{ws_name}_corr_joy_avg"].extractY(), [[9, 8, 7]])

        AnalysisDataService.clear()
        with (
            patch("mvesuvio.util.general_helpers.get_workspace_name_candidates", return_value=[ws_name]),
            patch("mvesuvio.default_config.experiment_template.run_fitting.SaveAscii"),
            patch("mvesuvio.default_config.experiment_template.run_fitting.FitInYSpace") as fitting,
        ):
            self.assertTrue(run_y_space_reduction_and_fit(ForwardFittingInputs))

        fitting.assert_called_once()
        np.testing.assert_array_equal(fitting.call_args.args[1].extractY(), [[9, 8, 7]])
        np.testing.assert_array_equal(fitting.call_args.args[2].extractY(), [[9, 8, 7]])
        self.assertEqual(fitting.call_args.args[3].name(), f"{ws_name}_corr_ws_resolution")
        fitting.return_value.run.assert_called_once_with()

    def test_uses_ads_fse_workspaces_without_loading_from_disk(self):
        candidate = "front_0"
        for suffix in ("ws_resolution", "joy", "q"):
            CreateWorkspace(
                DataX=[0, 1, 2],
                DataY=[1, 2, 3],
                DataE=[1, 1, 1],
                NSpec=1,
                UnitX="TOF",
                OutputWorkspace=f"{candidate}_{suffix}",
            )

        with (
            patch(
                "mvesuvio.util.general_helpers.get_workspace_name_candidates",
                return_value=[candidate],
            ),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.run_fse_fitting") as fse_fitting,
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_corrected_outputs") as save_corrected,
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.general_helpers.load_saved_fitting_input_workspaces"
            ) as mock_load,
        ):
            fse_fitting.side_effect = lambda _, __, ___, ____, corrected_name: CreateWorkspace(
                DataX=[0, 1, 2],
                DataY=[1, 2, 3],
                DataE=[1, 1, 1],
                NSpec=1,
                UnitX="TOF",
                OutputWorkspace=corrected_name,
            )
            run_fse_correction_for_inputs(ForwardFSEFittingInputs)

        mock_load.assert_not_called()
        fse_fitting.assert_called_once()
        save_corrected.assert_called_once()

    def test_fse_correction_runs_for_each_available_candidate(self):
        workspaces = {
            "first_ws_resolution": object(),
            "first_joy": object(),
            "first_q": object(),
            "first_corr_joy": object(),
            "second_ws_resolution": object(),
            "second_joy": object(),
            "second_q": object(),
            "second_corr_joy": object(),
        }
        with (
            patch(
                "mvesuvio.util.general_helpers.get_workspace_name_candidates",
                return_value=["first", "second"],
            ),
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.AnalysisDataService",
                Mock(doesExist=workspaces.__contains__),
            ),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.mtd", workspaces),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.run_fse_fitting") as fse_fitting,
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_corrected_outputs") as save_corrected,
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.general_helpers.load_saved_fitting_input_workspaces"
            ) as mock_load,
        ):
            run_fse_correction_for_inputs(ForwardFSEFittingInputs)

        mock_load.assert_not_called()
        self.assertEqual(
            fse_fitting.call_args_list,
            [
                call(
                    workspaces["first_ws_resolution"],
                    workspaces["first_joy"],
                    workspaces["first_q"],
                    ForwardFSEFittingInputs,
                    "first_corr_joy",
                ),
                call(
                    workspaces["second_ws_resolution"],
                    workspaces["second_joy"],
                    workspaces["second_q"],
                    ForwardFSEFittingInputs,
                    "second_corr_joy",
                ),
            ],
        )
        self.assertEqual(
            save_corrected.call_args_list,
            [
                call("first", workspaces["first_ws_resolution"], workspaces["first_corr_joy"]),
                call("second", workspaces["second_ws_resolution"], workspaces["second_corr_joy"]),
            ],
        )
        with (
            patch("mvesuvio.util.general_helpers.get_workspace_name_candidates", return_value=["first"]),
            patch(
                "mvesuvio.default_config.experiment_template.run_fse_correction.AnalysisDataService",
                Mock(doesExist=workspaces.__contains__),
            ),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.mtd", workspaces),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.run_fse_fitting") as fse_fitting,
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_corrected_outputs"),
        ):
            run_fse_correction_for_inputs(ForwardFSEFittingInputs)
        fse_fitting.assert_called_once()

    def test_loads_fse_correction_workspaces_from_disk_when_missing_from_ads(self):
        with tempfile.TemporaryDirectory() as output_dir:
            FilesManager.set_experiment_dir(output_dir)
            AnalysisDataService.clear()

            candidate = "front_0"
            output_directory = FilesManager.get_reduction_outputs_dir()
            for suffix in ("ws_resolution", "joy", "q"):
                workspace = CreateWorkspace(
                    DataX=[0, 1, 2],
                    DataY=[1, 2, 3],
                    DataE=[1, 1, 1],
                    NSpec=1,
                    UnitX="TOF",
                    OutputWorkspace=f"{candidate}_{suffix}",
                )
                SaveNexus(workspace, str(output_directory / f"{candidate}_{suffix}.nxs"))

            AnalysisDataService.clear()

            with (
                patch(
                    "mvesuvio.util.general_helpers.get_workspace_name_candidates",
                    return_value=[candidate],
                ),
                patch("mvesuvio.default_config.experiment_template.run_fse_correction.run_fse_fitting") as fse_fitting,
                patch("mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_corrected_outputs") as save_corrected,
            ):
                fse_fitting.side_effect = lambda _, __, ___, ____, corrected_name: CreateWorkspace(
                    DataX=[0, 1, 2],
                    DataY=[1, 2, 3],
                    DataE=[1, 1, 1],
                    NSpec=1,
                    UnitX="TOF",
                    OutputWorkspace=corrected_name,
                )
                run_fse_correction_for_inputs(ForwardFSEFittingInputs)

            fse_fitting.assert_called_once()
            save_corrected.assert_called_once()
            self.assertTrue(AnalysisDataService.doesExist(f"{candidate}_ws_resolution"))
            self.assertTrue(AnalysisDataService.doesExist(f"{candidate}_joy"))
            self.assertTrue(AnalysisDataService.doesExist(f"{candidate}_q"))

    def test_fse_does_not_load_incomplete_candidate_even_if_ads_supplies_missing_workspace(self):
        for missing_suffix in ("ws_resolution", "joy", "q"):
            with self.subTest(missing_suffix=missing_suffix), tempfile.TemporaryDirectory() as output_dir:
                FilesManager.set_experiment_dir(output_dir)
                output_directory = FilesManager.get_reduction_outputs_dir()
                for suffix in ("ws_resolution", "joy", "q", "joy_avg"):
                    if suffix == missing_suffix:
                        continue
                    name = f"front_0_{suffix}"
                    workspace = CreateWorkspace(DataX=[0, 1, 2], DataY=[1, 2, 3], NSpec=1, OutputWorkspace=name)
                    SaveNexus(workspace, str(output_directory / f"{name}.nxs"))
                AnalysisDataService.clear()
                CreateWorkspace(DataX=[0, 1, 2], DataY=[1, 2, 3], NSpec=1, OutputWorkspace=f"front_0_{missing_suffix}")

                with (
                    patch("mvesuvio.util.general_helpers.get_workspace_name_candidates", return_value=["front_0"]),
                    patch("mvesuvio.util.general_helpers.Load") as load,
                    patch("mvesuvio.default_config.experiment_template.run_fse_correction.run_fse_fitting") as fitting,
                    patch("mvesuvio.default_config.experiment_template.run_fse_correction.logger") as logger,
                ):
                    run_fse_correction_for_inputs(ForwardFSEFittingInputs)

                load.assert_not_called()
                fitting.assert_not_called()
                logger.warning.assert_called_once()
                AnalysisDataService.clear()

    def test_fse_loads_complete_disk_candidate_without_overwriting_complete_ads_candidate(self):
        output_directory = FilesManager.get_reduction_outputs_dir()
        for candidate in ("first", "second"):
            for suffix in ("ws_resolution", "joy", "q"):
                name = f"{candidate}_{suffix}"
                workspace = CreateWorkspace(DataX=[0, 1, 2], DataY=[1, 2, 3], NSpec=1, OutputWorkspace=name)
                SaveNexus(workspace, str(output_directory / f"{name}.nxs"))
        AnalysisDataService.clear()
        for suffix in ("ws_resolution", "joy", "q"):
            CreateWorkspace(DataX=[0, 1, 2], DataY=[7, 8, 9], NSpec=1, OutputWorkspace=f"first_{suffix}")

        with (
            patch("mvesuvio.util.general_helpers.get_workspace_name_candidates", return_value=["first", "second"]),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.run_fse_fitting") as fitting,
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.save_fse_corrected_outputs"),
        ):
            fitting.side_effect = lambda _, __, ___, ____, name: CreateWorkspace(
                DataX=[0, 1, 2], DataY=[1, 2, 3], NSpec=1, OutputWorkspace=name
            )
            run_fse_correction_for_inputs(ForwardFSEFittingInputs)

        self.assertEqual([item.args[4] for item in fitting.call_args_list], ["first_corr_joy", "second_corr_joy"])
        np.testing.assert_array_equal(mtd["first_joy"].extractY(), [[7, 8, 9]])
        np.testing.assert_array_equal(mtd["second_joy"].extractY(), [[1, 2, 3]])

    def test_fse_correction_does_not_use_workspaces_missing_from_reduction_outputs(self):
        with (
            patch.object(ForwardFSEFittingInputs, "name_of_subtracted_workspace", "front"),
            patch.object(ForwardFSEFittingInputs, "overwrite_analysis_input_workspace", ""),
            patch.object(ForwardFSEFittingInputs, "number_of_iterations_for_corrections", 0),
            patch.object(ForwardFSEFittingInputs, "run_this_fitting_type", True),
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.run_fse_fitting") as fse_fitting,
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.logger") as logger,
            patch("mvesuvio.default_config.experiment_template.run_fse_correction.general_helpers.make_summarised_log_file"),
        ):
            run_fse_correction(configure_with_main=False)

        fse_fitting.assert_not_called()
        logger.warning.assert_called_once()
