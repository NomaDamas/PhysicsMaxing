# Ralphthon participant instructions

The team entry point is `submission/wrapper.py`. Keep the class name `Wrapper` and its `load`, `info` and `predict` methods. Put team helpers beside it and commit every file the policy needs. The organizer loads that directory from the submitted Git commit.

- Use the four RGB cameras, the 62 measured joint positions and the task prompt passed to `predict`. The image supplies `BaseClient`. Its `predict(images, state, prompt)` calls the fixed OpenWAM service and returns 32 rows of 62 absolute joint targets. The runner executes the first 16. Keep the declared camera, joint and action contract.
- Develop on the public samples. Run the wrapper from the team's writable checkout and the simulator from the supplied evaluator checkout. Restart the team wrapper after editing Python. The commands and output paths are in the [participant guide](README.md#ralphthon-participant-guide).
- Keep policy code within the observation contract. Do not read simulator internals, hidden starts, grading files, other teams' data or credentials. Do not change task predicates, physics, evaluation inputs or the shared OpenWAM service to influence a score. Report a scoring defect to the organizers.
- Keep credentials in the provided runtime secret files. Do not commit tokens, weights, generated results or videos. Submit the team repository URL and the full commit SHA before the organizer's deadline.
