import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from mantid.api import AnalysisDataService
from mantid.kernel import logger
from mantid.simpleapi import CloneWorkspace, DeleteWorkspace, Load, SumSpectra

from mvesuvio.globals import Mode, ModeRunning, ScatteringType, Tags
from mvesuvio.util.files_manager import FilesManager


def load_experiment_modules(script_file: str) -> tuple[ModuleType, ModuleType]:
    """Load sibling fitting models and reduction inputs when running an experiment script."""
    directory = Path(script_file).resolve().parent

    def load_module(name: str, path: Path) -> ModuleType:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load {path.stem} module from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    models_path = directory / "fitting_models.py"
    models_name = f"_mvesuvio_local_fitting_models:{models_path}"
    if models_name not in sys.modules:
        sys.modules[models_name] = load_module(models_name, models_path)
    models = sys.modules[models_name]

    reduction = load_module(
        "mvesuvio.default_config.experiment_template._local_run_reduction",
        directory / "run_reduction.py",
    )
    return models, reduction


def load_saved_fitting_input_workspaces(
    input_directory: Path,
    workspace_suffixes: tuple[str, ...] = (),
    *,
    required_workspace_names: tuple[str, ...] | None = None,
    optional_workspace_names: tuple[str, ...] = (),
) -> bool:
    """Load matching workspaces, or require an exact set before loading optional names."""
    if not input_directory.exists():
        logger.notice(f"No saved fitting input workspaces found in {input_directory}. Skipping workspace reload.")
        return False

    if required_workspace_names is not None:
        workspace_files = [input_directory / f"{name}.nxs" for name in required_workspace_names]
        missing_files = [path for path in workspace_files if not path.is_file()]
        if missing_files:
            logger.notice(f"Missing fitting input workspaces in {input_directory}: {', '.join(path.name for path in missing_files)}.")
            return False
        optional_files = (input_directory / f"{name}.nxs" for name in optional_workspace_names)
        workspace_files.extend(path for path in optional_files if path.is_file())
    else:
        workspace_files = sorted(
            path for path in input_directory.glob("*.nxs") if not workspace_suffixes or path.stem.endswith(workspace_suffixes)
        )
    logger.notice(f"Loading saved fitting input workspaces from {input_directory} ({len(workspace_files)} file(s)).")
    for workspace_file in workspace_files:
        workspace_name = workspace_file.stem
        logger.notice(f"Loading workspace {workspace_name} from {workspace_file.name}.")
        Load(Filename=str(workspace_file), OutputWorkspace=workspace_name)
    return bool(workspace_files)


def get_workspace_name_candidates(analysis_inputs: Any) -> list[str]:
    """Return unique candidate workspace names in preferred lookup order."""
    iteration = str(analysis_inputs.number_of_iterations_for_corrections)
    overwrite_workspace = get_workspace_name_if_path(analysis_inputs.overwrite_analysis_input_workspace)
    base_workspace_names = [
        overwrite_workspace,
        str(analysis_inputs.name_of_subtracted_workspace or "").strip(),
    ]
    base_workspace_names = [name for name in base_workspace_names if name]

    candidates: list[str] = []
    for base_workspace_name in base_workspace_names:
        for candidate in (f"{base_workspace_name}_{iteration}", base_workspace_name):
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates


def get_scattering_type(inputs_class: Any) -> ScatteringType:
    """Infer scattering type from user inputs."""
    name = str(getattr(inputs_class, "name", "")).lower()
    class_name = getattr(inputs_class, "__name__", "").lower()
    mode = str(getattr(inputs_class, "mode", "")).lower().replace(" ", "")

    if (
        name.startswith(Tags.BACKWARD.value.lower())
        or ModeRunning.BACKWARD.value.lower() in class_name
        or mode == Mode.DOUBLE_DIFFERENCE.value.lower()
    ):
        return ScatteringType.BACKWARD

    if (
        name.startswith(Tags.FORWARD.value.lower())
        or ModeRunning.FORWARD.value.lower() in class_name
        or mode == Mode.SINGLE_DIFFERENCE.value.lower()
    ):
        return ScatteringType.FORWARD

    raise ValueError(f"Could not infer scattering type for input class: {inputs_class}")


def pass_data_into_ws(dataX, dataY, dataE, ws):
    "Modifies ws data to input data"
    dataX = np.atleast_2d(dataX)
    dataY = np.atleast_2d(dataY)
    dataE = np.atleast_2d(dataE)
    for i in range(ws.getNumberHistograms()):
        ws.dataX(i)[:] = dataX[i, :]
        ws.dataY(i)[:] = dataY[i, :]
        ws.dataE(i)[:] = dataE[i, :]
    return ws


def extractWS(ws):
    """Directly extracts data from a workspace into arrays."""
    return ws.extractX(), ws.extractY(), ws.extractE()


def weighted_average_spectra(ws, output_workspace=None):
    """Average by inverse variance, or equally over nonzero finite points when all errors are absent."""
    dataY = ws.extractY()
    dataE = ws.extractE()

    # Set errors to unit so SumSpectra can handle data without errors.
    no_errors = np.all(dataE == 0)
    if no_errors:
        ws_input = CloneWorkspace(InputWorkspace=ws, OutputWorkspace=ws.name() + "_unit_errors")
        for index in range(ws_input.getNumberHistograms()):
            ws_input.dataE(index)[:] = np.where((dataY[index] != 0) & np.isfinite(dataY[index]), 1.0, 0.0)
    else:
        ws_input = ws

    ws_avg = SumSpectra(
        InputWorkspace=ws_input,
        WeightedSum=True,
        MultiplyBySpectra=False,
        OutputWorkspace=output_workspace if output_workspace is not None else ws.name() + "_avg",
    )

    if no_errors:
        DeleteWorkspace(ws_input)
        ws_avg.dataE(0)[:] = 0
    return ws_avg


def print_table_workspace(table, precision=3):
    table_dict = table.toDict()
    # Convert floats into strings
    for key, values in table_dict.items():
        new_column = [int(item) if (isinstance(item, float) and item.is_integer()) else item for item in values]
        table_dict[key] = [f"{item:.{precision}f}" if isinstance(item, float) else str(item) for item in new_column]

    max_spacing = [max([len(item) for item in values] + [len(key)]) for key, values in table_dict.items()]
    header = "|" + "|".join(f"{item}{' ' * (spacing - len(item))}" for item, spacing in zip(table_dict.keys(), max_spacing)) + "|"
    logger.notice(f"Table {table.name()}:")
    logger.notice(" " + "-" * (len(header) - 2) + " ")
    logger.notice(header)
    for i in range(table.rowCount()):
        table_row = "|".join(
            f"{values[i]}{' ' * (spacing - len(str(values[i])))}" for values, spacing in zip(table_dict.values(), max_spacing)
        )
        logger.notice("|" + table_row + "|")
    logger.notice(" " + "-" * (len(header) - 2) + " ")


def make_summarised_log_file() -> None:
    pattern = re.compile(r"^\d{4}-\d{2}-\d{2}")
    try:
        with open(FilesManager.get_mantid_log_file(), "r") as infile, open(FilesManager.get_summarised_log_file(), "w") as outfile:
            for line in infile:
                if "VesuvioAnalysisRoutine" in line:
                    outfile.write(line)

                if "Notice Python" in line:  # For Fitting notices
                    outfile.write(line)

                if not pattern.match(line):
                    outfile.write(line)
    except OSError:
        logger.error("Mantid log file not available. Unable to produce a summarized log file for this routine.")


def load_overwritten_workspace_if_specified(analysis_inputs: Any) -> str:
    """Load a workspace override from ADS or disk when an analysis input class specifies one."""

    override = str(getattr(analysis_inputs, "overwrite_analysis_input_workspace", "") or "")

    if not override:
        return ""

    if AnalysisDataService.doesExist(override):
        SumSpectra(InputWorkspace=override, OutputWorkspace=override + "_sum")
        return override

    if Path(override).exists():
        override_name = Path(override).stem
        Load(Filename=override, OutputWorkspace=override_name)
        SumSpectra(InputWorkspace=override_name, OutputWorkspace=override_name + "_sum")
        return override_name
    raise ValueError(f"Override workspace not in ADS and not a path: {override}")


def get_workspace_name_if_path(path_or_name: str) -> str:
    """Return the workspace name if the input is a path, otherwise return the input as is."""
    path_obj = Path(path_or_name)
    if path_obj.exists():
        return path_obj.stem
    return path_or_name
