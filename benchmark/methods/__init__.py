"""Every method, ours and baselines. Importing this package registers each with benchmark.register.

One module or subpackage per method; third-party code goes under <method>/vendor/ with its license.
"""

from . import botorch_fixed  # noqa: F401
from . import cmaes  # noqa: F401
from . import ffbo  # noqa: F401
from . import kundu  # noqa: F401
from . import ours  # noqa: F401  (registers "ours")
from . import random_prior  # noqa: F401
from . import shared  # noqa: F401  (registers "shared", the 2x2 cells)
from . import shilton  # noqa: F401
from . import vien  # noqa: F401
