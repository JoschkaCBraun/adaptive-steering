# Changelog

## [2024-01-20] - Major Refactoring: Unified Dataset-Agnostic API

### Changed
- **Unified Prompt Generation**: Replaced dataset-specific functions with single `get_summary_prompt()` function
  - Deprecated: `get_newts_summary_prompt()`, `get_arxiv_abstract_prompt()`, `get_samsum_summary_prompt()`
  - New: `get_summary_prompt(text, dataset, ...)`
- **Unified Prompt Engineering**: Created single script for all datasets
  - Old: `apply_prompt_engineering_to_NEWTS.py` (NEWTS only)
  - New: `apply_prompt_engineering_to_dataset.py` (supports NEWTS, ArXiv, SamSum)
- **Updated all code references** to use the new unified API
- **Parameter naming**: First parameter standardized to `text` (was `article`/`paper`/`conversation`)

### Added
- Full prompt engineering support for ArXiv and SamSum datasets
- Comprehensive documentation:
  - `docs/prompt_engineering_guide.md` - Complete usage guide
  - `docs/refactoring_migration_guide.md` - Migration instructions
- Dataset parameter to all prompt generation functions

### Benefits
- **No code duplication**: Single implementation for all datasets
- **Easier maintenance**: Changes only need to be made once
- **Consistent behavior**: All datasets processed identically
- **Extensibility**: Easy to add new datasets

### Migration Required
Users need to update their code:
```python
# Old
prompt = get_newts_summary_prompt(article="...")

# New  
prompt = get_summary_prompt(text="...", dataset="newts")
```

See `docs/refactoring_migration_guide.md` for detailed migration instructions.