from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from mantid.api import AnalysisDataService, Workspace
from mantid.kernel import logger
from mantid.simpleapi import mtd
from scipy.optimize import NonlinearConstraint, OptimizeResult, minimize

import mvesuvio
from mvesuvio import ConfigArgInputs
from mvesuvio.globals import (
    CORRECTED_WORKSPACE_SUFFIX,
    JOY_AVG_WORKSPACE_SUFFIX,
    JOY_WORKSPACE_SUFFIX,
    Q_WORKSPACE_SUFFIX,
    RESOLUTION_WORKSPACE_SUFFIX,
    WORKSPACE_FSE_SUFFIX,
    FSEFitWith,
)
from mvesuvio.util import fitting_helpers, general_helpers
from mvesuvio.util.files_manager import FilesManager
from mvesuvio.util.fse_correction_helpers import (
    save_fse_corrected_outputs,
    save_fse_fit_results,
    subtract_fse_contribution,
)
from mvesuvio.util.general_helpers import extractWS
from mvesuvio.util.global_fit_builder import FSE_INTENSITY_PARAMETER, GlobalFitWithFSEBuilder
from mvesuvio.util.model_manager import model_manager

if TYPE_CHECKING or (__package__ and __name__ != "mantidqt.widgets.codeeditor.execution"):
    from .fitting_models import FittingModel, register_fitting_models
    from .run_reduction import BackwardAnalysisInputs, ForwardAnalysisInputs
else:
    _fitting_models, _run_reduction = general_helpers.load_experiment_modules(__file__)
    FittingModel = _fitting_models.FittingModel
    register_fitting_models = _fitting_models.register_fitting_models
    BackwardAnalysisInputs = _run_reduction.BackwardAnalysisInputs
    ForwardAnalysisInputs = _run_reduction.ForwardAnalysisInputs


register_fitting_models()


class BackwardFSEFittingInputs(BackwardAnalysisInputs):
    run_this_fitting_type = False
    fitting_model = FittingModel.GAUSS
    fit_fse_with = FSEFitWith.FREE_SHARED
    initial_fse_width = 5.0
    tie_fse_width_to_model_param = "sigma"


class ForwardFSEFittingInputs(ForwardAnalysisInputs):
    run_this_fitting_type = True
    fitting_model = FittingModel.GAUSS
    fit_fse_with = FSEFitWith.FREE_UNSHARED
    initial_fse_width = 3.0
    tie_fse_width_to_model_param = "sigma"


def run_fse_fitting(
    ws_resolution: Workspace,
    ws_joy: Workspace,
    ws_q: Workspace,
    fitting_inputs: type[BackwardFSEFittingInputs] | type[ForwardFSEFittingInputs],
    corrected_joy_name: str,
) -> tuple[GlobalFitWithFSEBuilder, OptimizeResult]:
    data_x, data_y, data_e = extractWS(ws_joy)
    _, res_y, _ = extractWS(ws_resolution)
    q = ws_q.extractY()

    definition = model_manager.get_model(fitting_inputs.fitting_model)
    initial_parameters = dict(definition.default_parameters)
    shared_parameters = tuple(definition.shared_parameters)
    fit_fse_with = FSEFitWith(fitting_inputs.fit_fse_with)
    model_width_parameter = None
    if fit_fse_with in (FSEFitWith.FREE_SHARED, FSEFitWith.FREE_UNSHARED):
        initial_parameters[FSE_INTENSITY_PARAMETER] = fitting_inputs.initial_fse_width**4 / 3
        if fit_fse_with is FSEFitWith.FREE_SHARED:
            shared_parameters += (FSE_INTENSITY_PARAMETER,)
    elif fit_fse_with is FSEFitWith.TIED_TO_MODEL:
        definition.parameter(fitting_inputs.tie_fse_width_to_model_param)
        model_width_parameter = fitting_inputs.tie_fse_width_to_model_param

    builder = GlobalFitWithFSEBuilder(
        data_x,
        data_y,
        data_e,
        res_y,
        definition.function,
        initial_parameters,
        shared_parameters,
        q=q,
        model_width_parameter=model_width_parameter,
        VECTORISED=definition.VECTORISED,
    )

    initial_vector = builder.initial_vector()
    initial_cost = builder.cost_function(initial_vector)
    # Normalize large objectives without shrinking an already small unweighted cost.
    cost_scale = max(1.0, min(initial_cost, np.count_nonzero(builder.valid)))
    result = minimize(
        lambda parameters: builder.cost_function(parameters) / cost_scale,
        initial_vector,
        method="SLSQP",
        constraints=[NonlinearConstraint(builder.constraint_function, 0, np.inf)],
        bounds=builder.optimizer_bounds(),
        options={"maxiter": 2000, "ftol": 1e-10, "disp": True},
    )
    if not result.success:
        raise RuntimeError(f"FSE fit failed for {ws_joy.name()}: {result.message}")

    result.fun = builder.cost_function(result.x)
    if getattr(result, "jac", None) is not None:
        result.jac *= cost_scale
    if getattr(result, "multipliers", None) is not None:
        result.multipliers *= cost_scale
    covariance = builder.parameter_covariance(result.x)
    degrees_of_freedom = max(int(np.count_nonzero(builder.valid)) - result.x.size, 1)
    reduced_chi2 = builder.cost_function(result.x) / degrees_of_freedom
    parameter_names, parameter_values, parameter_errors = builder.reporting_parameters(result.x, covariance)
    fitting_helpers.create_table_for_fse_fit_parameters(
        ws_joy.name() + f"_{WORKSPACE_FSE_SUFFIX[fit_fse_with]}",
        parameter_names,
        parameter_values,
        parameter_errors,
        reduced_chi2,
    )
    _, _, ws_fse = save_fse_fit_results(ws_joy, builder, result, fit_fse_with, covariance)
    subtract_fse_contribution(ws_joy, ws_fse, corrected_joy_name, fit_fse_with)
    return builder, result


def run_fse_correction_for_inputs(
    fitting_inputs: type[BackwardFSEFittingInputs] | type[ForwardFSEFittingInputs],
) -> None:
    workspace_name_candidates = general_helpers.get_workspace_name_candidates(fitting_inputs)
    candidate_names = []
    for candidate in workspace_name_candidates:
        candidate_names.append(
            (
                candidate,
                (
                    candidate + RESOLUTION_WORKSPACE_SUFFIX,
                    candidate + JOY_WORKSPACE_SUFFIX,
                    candidate + Q_WORKSPACE_SUFFIX,
                ),
            )
        )

    found_candidate = False
    for candidate, names in candidate_names:
        resolution_name, joy_name, q_name = names
        if not all(AnalysisDataService.doesExist(name) for name in names) and not (
            general_helpers.load_saved_fitting_input_workspaces(
                FilesManager.get_reduction_outputs_dir(),
                required_workspace_names=names,
                optional_workspace_names=(candidate + JOY_AVG_WORKSPACE_SUFFIX,),
            )
        ):
            continue
        if all(AnalysisDataService.doesExist(name) for name in names):
            found_candidate = True
            corrected_name = candidate + CORRECTED_WORKSPACE_SUFFIX + JOY_WORKSPACE_SUFFIX
            run_fse_fitting(mtd[resolution_name], mtd[joy_name], mtd[q_name], fitting_inputs, corrected_name)
            save_fse_corrected_outputs(candidate, mtd[resolution_name], mtd[corrected_name])

    if not found_candidate:
        logger.warning(
            "Could not find expected derived workspaces "
            + ", ".join(
                f"({name}{RESOLUTION_WORKSPACE_SUFFIX}, {name}{JOY_WORKSPACE_SUFFIX}, {name}{Q_WORKSPACE_SUFFIX})"
                for name in workspace_name_candidates
            )
            + ". Skipping FSE correction."
        )


def run_fse_correction(configure_with_main: bool = True) -> None:
    if configure_with_main:
        FilesManager.reset_experiment_dir()
        mvesuvio.main(ConfigArgInputs(experiment_dir=str(Path(__file__).parent), ip_dir=""))

    for fitting_inputs in (BackwardFSEFittingInputs, ForwardFSEFittingInputs):
        if fitting_inputs.run_this_fitting_type:
            run_fse_correction_for_inputs(fitting_inputs)
    general_helpers.make_summarised_log_file()


if (__name__ == "__main__") or (__name__ == "mantidqt.widgets.codeeditor.execution"):
    run_fse_correction()
