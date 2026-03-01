"""Basic tests for DEID Lab."""
import pytest
from pathlib import Path
from deid_lab.recipe.parser import RecipeParser
from deid_lab.types import FilterType, ActionType


def test_recipe_parser():
    """Test basic recipe parsing."""
    recipe_path = Path(__file__).parent.parent / "recipes" / "example_recipe.dicom"
    
    if not recipe_path.exists():
        pytest.skip(f"Recipe file not found: {recipe_path}")
    
    parser = RecipeParser()
    recipe = parser.parse(str(recipe_path))
    
    # Verify parsing worked
    assert recipe is not None
    assert len(recipe.rules) > 0
    assert len(recipe.header_actions) > 0
    
    # Check filter types
    filter_types = {r.filter_type for r in recipe.rules}
    assert FilterType.WHITELIST in filter_types or FilterType.BLACKLIST in filter_types


def test_types_import():
    """Test that all core types can be imported."""
    from deid_lab.types import (
        Recipe,
        Rule,
        FilterType,
        ActionType,
        FileAuditLog,
        JobMetadata,
    )
    
    assert Recipe is not None
    assert Rule is not None
    assert FilterType is not None
    assert ActionType is not None
    assert FileAuditLog is not None
    assert JobMetadata is not None


def test_rule_engine_import():
    """Test that rule engine can be imported."""
    from deid_lab.recipe.engine import RuleEngine
    
    engine = RuleEngine()
    assert engine is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
