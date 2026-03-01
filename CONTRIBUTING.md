# Contributing to DEID Lab

Thank you for your interest in contributing to DEID Lab!

## Development Setup

1. **Fork and clone the repository**
   ```bash
   git clone https://github.com/<your-username>/deid_lab.git
   cd deid_lab
   ```

2. **Create a development environment**
   ```bash
   # Using conda (recommended)
   conda env create -f environment.yml
   conda activate deid-lab-dev
   
   # Or using venv
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -e ".[dev]"
   ```

3. **Install pre-commit hooks** (optional but recommended)
   ```bash
   pip install pre-commit
   pre-commit install
   ```

## Making Changes

1. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** following these guidelines:
   - Write clear, descriptive commit messages
   - Follow PEP 8 style guidelines
   - Add docstrings to new functions and classes
   - Update documentation as needed

3. **Test your changes**
   ```bash
   # Run linting
   ruff check deid_lab/
   
   # Run formatting
   black deid_lab/
   
   # Run type checking
   mypy deid_lab/ --ignore-missing-imports
   
   # Run tests (when available)
   pytest tests/
   ```

4. **Commit and push**
   ```bash
   git add .
   git commit -m "Brief description of changes"
   git push origin feature/your-feature-name
   ```

5. **Create a Pull Request**
   - Go to the repository on GitHub
   - Click "New Pull Request"
   - Select your feature branch
   - Fill out the PR template with details about your changes

## Pull Request Guidelines

- **Describe your changes**: Explain what and why, not just how
- **Reference issues**: If fixing a bug or implementing a feature request, reference the issue number
- **Keep it focused**: One PR should address one feature/fix
- **Update documentation**: Include README updates if adding new features
- **Pass CI checks**: All automated tests must pass

## Continuous Integration

When you create a pull request, GitHub Actions will automatically:
- Test your code on multiple Python versions (3.9-3.12)
- Test on multiple operating systems (Ubuntu, Windows, macOS)
- Check code formatting and linting
- Run the test suite
- Verify the package builds correctly

All checks must pass before merging.

## Release Process (Maintainers Only)

Releases are automated via GitHub Actions:

1. **Update version** in `pyproject.toml`
2. **Commit the version change**
   ```bash
   git commit -am "Bump version to v0.2.0"
   git push
   ```
3. **Create and push a tag**
   ```bash
   git tag v0.2.0
   git push origin v0.2.0
   ```
4. **GitHub Actions will automatically**:
   - Build the package
   - Publish to PyPI
   - Build conda packages
   - Create a GitHub release

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on what is best for the community
- Show empathy towards other contributors

## Questions?

Feel free to open an issue for:
- Bugs and problems
- Feature requests
- Documentation improvements
- General questions

Thank you for contributing! 🎉
