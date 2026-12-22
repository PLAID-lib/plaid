# %% Imports


import pytest

from plaid.utils import base


# %% Tests
class Test_base:
    def test_generate_random_ASCII(self):
        base.generate_random_ASCII()
        with pytest.raises(ValueError, match="size"):
            base.generate_random_ASCII(0)

    def test_safe_len(self):
        assert base.safe_len([0, 1]) == 2
        assert base.safe_len(0) == 0
