"""Offline trial of Memorilla as a "this reminds me of..." hunch.

Design: docs/superpowers/specs/2026-12-25-memorilla-hunch-trial-design.md. Nothing here runs in a
service. A hunch only proposes ids of past messages; it never writes a story, and Orion checks every
proposal against the original message.
"""
