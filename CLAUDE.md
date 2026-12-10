# Puls Events — instructions

## Developer
- Senior Java / Spring backend engineer, new to Python. Communicates in French.

## Code
- Simple, readable Python that a beginner can follow: clarity over clever idioms.
- Use advanced features (generators, async, lazy initialization…) only when really needed, and explain them briefly.
- Layered architecture like Spring Boot: model, extraction / storage (repository), service, web (controller).
  Each layer = an ABC interface + its implementations, wired by hand in `config.py`.
- No hexagonal vocabulary (ports, adapters, domain).

## Comments and documentation
- Comments and docstrings in French, short. Explain only what is specific to Python or to a library;
  do not re-explain basic Python nor design concepts the developer already masters (DI, layering, fakes).
- No Java / Spring references in code, tests, README. Java analogies go in the chat only.
- Always check and update `README.md` (in French) after a change.
- `presentation.md` holds the defense notes: detailed technical choices, measures, likely jury questions.

## Tests
- Always add unit tests, with hand-written fakes implementing the interfaces.
- Add integration tests (`-m integration`) when a real external system matters; they must never touch real data (PostgreSQL tests use the `puls_events_test` database).
- Run `uv run pytest` before finishing.
