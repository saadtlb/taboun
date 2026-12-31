"""The bots, one class per version, and the registry the tools read.

A bot id is ``taboun<lineage>_<number>``, for example ``taboun0_14``. Each class
carries a ``lineage`` attribute, ``classical`` for the 0.x versions.
"""

import re

from src.bot.taboun0_1 import Taboun0_1
from src.bot.taboun0_2 import Taboun0_2
from src.bot.taboun0_3 import Taboun0_3
from src.bot.taboun0_4 import Taboun0_4
from src.bot.taboun0_5 import Taboun0_5
from src.bot.taboun0_6 import Taboun0_6
from src.bot.taboun0_7 import Taboun0_7
from src.bot.taboun0_8 import Taboun0_8
from src.bot.taboun0_9 import Taboun0_9
from src.bot.taboun0_10 import Taboun0_10
from src.bot.taboun0_11 import Taboun0_11
from src.bot.taboun0_12 import Taboun0_12
from src.bot.taboun0_13 import Taboun0_13
from src.bot.taboun0_14 import Taboun0_14
from src.bot.taboun1_1 import Taboun1_1
from src.bot.taboun1_2 import Taboun1_2
from src.bot.taboun1_3 import Taboun1_3
from src.bot.taboun1_4 import Taboun1_4
from src.bot.taboun1_5 import Taboun1_5
from src.bot.taboun1_6 import Taboun1_6

BOT_REGISTRY = {
    "taboun0_1": Taboun0_1,
    "taboun0_2": Taboun0_2,
    "taboun0_3": Taboun0_3,
    "taboun0_4": Taboun0_4,
    "taboun0_5": Taboun0_5,
    "taboun0_6": Taboun0_6,
    "taboun0_7": Taboun0_7,
    "taboun0_8": Taboun0_8,
    "taboun0_9": Taboun0_9,
    "taboun0_10": Taboun0_10,
    "taboun0_11": Taboun0_11,
    "taboun0_12": Taboun0_12,
    "taboun0_13": Taboun0_13,
    "taboun0_14": Taboun0_14,
    "taboun1_1": Taboun1_1,
    "taboun1_2": Taboun1_2,
    "taboun1_3": Taboun1_3,
    "taboun1_4": Taboun1_4,
    "taboun1_5": Taboun1_5,
    "taboun1_6": Taboun1_6,
}

BOT_ID = re.compile(r"^taboun(\d+)_(\d+)$")


def display_name(bot_id: str) -> str:
    """``taboun0_14`` reads ``Taboun 0.14``. An unknown shape is returned as is."""
    match = BOT_ID.match(bot_id)
    if not match:
        return bot_id
    return f"Taboun {match.group(1)}.{match.group(2)}"


def lineage_of(bot_id: str) -> str:
    return BOT_REGISTRY[bot_id].lineage
