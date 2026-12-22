# CAREWSM Development Guidelines

## Coding conventions

- Support Python 3.12 and follow the project configuration in `pyproject.toml`.
- Follow the existing CAREWSM package layout and Chimera-ML integration conventions.
- Write simple, explicit, readable research code using PyTorch and Chimera-ML directly.
- Prefer deleting unnecessary code over introducing new abstractions.
- Use type annotations and concise docstrings for public components and registry factories.
- Preserve the `BaseModel.forward(Batch) -> ModelOutput` contract.
- Use existing Chimera-ML functionality instead of implementing duplicate training, data loading, metric, callback, or logging infrastructure.
- Do not introduce unnecessary wrappers, adapters, base classes, compatibility layers, helper factories, or generic frameworks.
- Do not define helper methods or functions that are called only once. Inline their logic at the call site.
- Extract helpers only when they are genuinely reused and improve readability.
- Prefer explicit control flow over deeply nested branches, speculative input support, and unnecessary defensive programming.
- Do not compress function definitions, control flow, or multiple statements onto one line.
- Do not use dense expressions or comprehensions when ordinary multi-line code is clearer.
- Separate every completed control-flow block (`if`, `elif`, `else`, `for`, `while`, `try`, `except`, `finally`, `with`, and `match`) from the next sibling statement or block with a blank line.
- Apply the same blank-line rule to nested control-flow blocks.
- Leave a blank line after a completed multi-line control-flow block before the next assignment, return, raise, or other statement.
- Keep imports, classes, methods, calculations, and tensor operations conventionally formatted.
- Keep tensor shapes explicit and understandable.
- Validate missing required inputs, incompatible tensor shapes, and invalid configuration using clear error messages where necessary.
- Do not introduce silent fallbacks or speculative alternative input formats.
- Preserve label masks, modality masks, temporal masks, and missing-label semantics.
- Make masked operations safe for fully masked rows and empty sequences where applicable.
- Use English for code comments and docstrings.

## Naming conventions

- Classes use PascalCase.
- Functions, methods, variables, filenames, and registry keys use snake_case.
- CAREWSM component classes use the `CAREWSM` prefix.
- Model classes follow the `CAREWSM<DescriptiveName>Model` convention.
- Model filenames and registry keys follow the `carewsm_<descriptive_name>_model` convention.
- Use corresponding component suffixes for datasets, datamodules, dataloaders, losses, metrics, callbacks, extractors, and other components.
- Component filenames must end with their component type, such as `_model.py`, `_dataset.py`, `_datamodule.py`, `_loss.py`, `_metric.py`, or `_callback.py`.
- Names must describe the actual architecture, algorithm, data representation, or responsibility.
- Do not use historical experiment identifiers, pilot identifiers, issue numbers, or temporary research labels in component names.
- Use descriptive modality and tensor names instead of unexplained abbreviations.
- Helper functions and helper methods must not have a leading underscore. Python special methods and framework-required overrides are exempt.
- Keep script and configuration names descriptive and consistent with the components they use.

## Chimera-ML integration

- Register public components using explicit registry decorators on named factory functions.
- Keep registry factories thin and readable.
- Preserve the `context` argument in registry factories, including factories that do not currently use it.
- Use existing Chimera-ML builder injection mechanisms for runtime dependencies.
- Do not introduce hidden global state or ad-hoc dependency lookup.
- Preserve the standard configuration structure of `name` and optional `params`.
- Keep component registration imports explicit in `src/chimera_plugin.py`.
- Use `Batch.inputs` for model input tensors, `Batch.masks` for canonical masks, and `Batch.meta` for auxiliary metadata.
- Models must explicitly select the inputs they require.
- Dataset and DataModule implementations must not contain model-specific architecture logic.
- Preserve public contracts unless a breaking change is explicitly authorized. When authorized, update all affected callers, configurations, and registrations together.

## Repository organization

- Organize source code, configurations, scripts, and logs by their actual subsystem.
- Keep only active implementations and required dependencies.
- Remove obsolete components instead of maintaining unused compatibility implementations.
- Do not create experiment-specific copies of reusable models, losses, datasets, or datamodules.
- Use one shared MLflow tracking database per experiment subsystem.
- Do not create a new tracking database for each experiment series.
- Do not create report-generation scripts or historical experiment documentation unless explicitly requested.

## Tests

- Do not create automated tests.
- Do not create test files, test directories, test fixtures, or testing infrastructure.
- Do not introduce testing dependencies.
- Verify implementation changes through source review, configuration validation, compilation, and direct runtime inspection when necessary.
- Do not confuse the prohibition on automated software tests with scientific TEST-set evaluation.
