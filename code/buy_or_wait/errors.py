"""Stable, actionable terminal failures without sensitive exception payloads."""

from enum import IntEnum


class ExitCode(IntEnum):
    CONFIGURATION = 2
    DATASET = 3
    MODEL = 4
    EVIDENCE = 5
    INVARIANT = 6
    PACKAGE = 7


class BuyOrWaitError(Exception):
    code = ExitCode.CONFIGURATION


class DatasetError(BuyOrWaitError):
    code = ExitCode.DATASET


class EvidenceError(BuyOrWaitError):
    code = ExitCode.EVIDENCE


class InvariantError(BuyOrWaitError):
    code = ExitCode.INVARIANT
