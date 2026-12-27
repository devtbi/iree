# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Exceptions raised when loading and calling compiled models."""

from collections.abc import Callable
import functools
from typing import Any

__all__ = ["ModelRuntimeError", "catch_errors"]


class ModelRuntimeError(Exception):
    """A compiled model could not be loaded or called."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


def catch_errors(message: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Re-raise any error of the decorated function as a ModelRuntimeError."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                raise ModelRuntimeError(message) from e

        return wrapper

    return decorator
