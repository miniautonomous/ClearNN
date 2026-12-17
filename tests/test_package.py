"""
File: test_package.py

Description: Checks that the layers package exports the correct classes.

Author: José Solomon, François Charette (miniautonomous@gmail.com)
"""
import layers


def test_all_layers_importable() -> None:
    """
        Test that every layer can be exported by the layers package.
    """
    for name in [
        "BaseLayer",
        "AttentionLayer",
        "ClassificationLayer",
        "ConvLayer",
        "EmbeddingLayer",
        "FullyConnectedLayer",
        "HiddenLayer",
        "LayerNormalization",
        "LinearLayer",
        "MlpLayer"
    ]:
        assert hasattr(layers, name), f"layers.{name} is missing"


def test_layer_normalization() -> None:
    """
        Confirm the source of the normalization.
    """
    assert layers.LayerNormalization.__module__ == "layers.layer_normalization"
