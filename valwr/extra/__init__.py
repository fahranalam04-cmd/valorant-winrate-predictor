"""Targeted extra collection, kept apart from the crawl.

The nightly crawler samples matches by snowballing through players' latest
games; the prospective holdout is defined as what *that* process collects.
Fetching chosen players' histories is a different sampling process, so
nothing here writes to the crawl database: everything goes to its own file
store (docs/DATA-EXTRA.md), and the crawl database is opened only through
`holdout.open_development`, read-only, to choose the lobbies.
"""
