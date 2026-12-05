"""Baseline methods. Importing this package registers every method with evaluation.register.

One subpackage per method; third-party code goes under <method>/vendor/ with its license.
"""

from . import botorch_fixed  # noqa: F401
from . import cmaes  # noqa: F401
from . import ffbo  # noqa: F401
from . import kundu  # noqa: F401
from . import random_prior  # noqa: F401
from . import shilton  # noqa: F401
from . import vien  # noqa: F401
