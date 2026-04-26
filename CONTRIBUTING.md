# Contributing to Deepfake Detection

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow
- Report inappropriate behavior

## Getting Started

### 1. Fork and Clone
```bash
git clone https://github.com/yourusername/deepfake-detection.git
cd deepfake-detection
```

### 2. Create Branch
```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 3. Set Up Development Environment
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Development Guidelines

### Code Style
- Follow PEP 8 conventions
- Use meaningful variable names
- Add docstrings to functions and classes
- Keep lines under 100 characters

### Commit Messages
```
[CATEGORY] Brief description

Detailed explanation if needed:
- Point 1
- Point 2

Closes #issue_number
```

Categories: `[FEAT]`, `[FIX]`, `[DOCS]`, `[REFACTOR]`, `[PERF]`, `[TEST]`

### Example
```
[FEAT] Add binary one-vs-real classifier

Implements binary classification model for distinguishing
one manipulation type from authentic faces:
- Adds OneVsRealDataset class
- Implements BCEWithLogitsLoss training
- Adds evaluation metrics for binary classification

Closes #45
```

## Testing

Before submitting:
1. Test on small dataset sample
2. Verify error handling
3. Check memory usage
4. Test on CPU and GPU

```bash
# Run a quick test
python src/training/dataloader.py \
    --data_dir ./test_data \
    --batch_size 8
```

## Documentation

- Update README.md for user-facing changes
- Add docstrings following NumPy/SciPy style
- Include usage examples for new features
- Update docs/ folder for major changes

### Docstring Template
```python
def function_name(param1, param2):
    """
    One-line summary.
    
    Longer description with more details about what
    the function does and how to use it.
    
    Args:
        param1 (type): Description of param1
        param2 (type): Description of param2
    
    Returns:
        type: Description of return value
    
    Example:
        >>> result = function_name(x, y)
        >>> print(result)
    """
```

## Pull Request Process

1. **Update Documentation**: Update README and relevant docs
2. **Add Tests**: Include test cases if applicable
3. **Create PR**: Push your branch and open a pull request
4. **PR Description**: 
   - Reference related issues
   - Describe changes clearly
   - Include before/after if visual
5. **Address Feedback**: Respond to review comments
6. **Merge**: Maintainers will merge after approval

### PR Template
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Related Issues
Closes #123

## Changes Made
- Point 1
- Point 2

## Testing
Describe testing performed

## Checklist
- [ ] Code follows style guidelines
- [ ] Documentation updated
- [ ] Tests passing
- [ ] No breaking changes
```

## Issue Reporting

### Bug Reports
```markdown
**Describe the bug**
Clear description of what happened

**Steps to reproduce**
1. Step 1
2. Step 2

**Expected behavior**
What should happen

**Environment**
- OS: [e.g., Ubuntu 22.04]
- Python: [e.g., 3.10]
- PyTorch: [e.g., 2.0.0]
- GPU: [e.g., RTX 3090]
```

### Feature Requests
```markdown
**Is your feature related to a problem?**
Description of use case

**Describe the feature**
What would you like added?

**Alternatives considered**
Other approaches tried

**Additional context**
Any other relevant info
```

## Types of Contributions

### 🐛 Bug Fixes
- Find and fix bugs
- Add regression tests
- Document the issue and fix

### ✨ Features
- New model architectures
- Additional evaluation metrics
- Preprocessing improvements
- Dataset support

### 📚 Documentation
- Improve README clarity
- Add usage examples
- Create tutorials
- Document API

### 🔍 Code Review
- Review pull requests
- Suggest improvements
- Share knowledge

### 📊 Research
- Run experiments
- Compare approaches
- Publish findings
- Add citations

## Development Tips

### Running Specific Stages
```bash
# Test just preprocessing
python src/preprocessing/preprocess_videos.py \
    --dataset_root ./test_data \
    --output_dir ./test_output \
    --num_per_category 2

# Test evaluation
python src/evaluation/evaluate_multiclass.py \
    --data_dir ./test_data \
    --model_path ./test_model.pth \
    --output_dir ./test_results
```

### Quick Testing
Create small test datasets:
```python
# Generate dummy edge band images for testing
import os
import numpy as np
from PIL import Image

os.makedirs('test_data/original', exist_ok=True)
os.makedirs('test_data/Deepfakes', exist_ok=True)

for i in range(5):
    img = Image.fromarray(np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8))
    img.save(f'test_data/original/test_{i}.png')
    img.save(f'test_data/Deepfakes/test_{i}.png')
```

### Profiling
```bash
# Profile a script
python -m cProfile -s cumulative src/preprocessing/preprocess_videos.py \
    --dataset_root ./test_data \
    --output_dir ./output
```

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- GitHub contributors page

## Questions?

- Open an issue with `[QUESTION]` tag
- Check existing issues/discussions
- Join project discussions

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing! 🚀
