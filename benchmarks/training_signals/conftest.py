"""Run the simulation suites via tests/test_training_signals.py in isolated interpreters.

They use the same filenames as the frozen experiments. Importing them into
the main test process would also change that process's numerical settings.
"""
collect_ignore = ["ContentResearch/test_lab.py", "TransferStudy/test_transfer.py", "ChannelPrototype/test_channels.py"]
