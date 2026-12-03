"""Shared building blocks used by every pipeline script.

Anything that both training and live prediction depend on (price loading,
feature definitions) lives here, so the two paths cannot drift apart.
"""
