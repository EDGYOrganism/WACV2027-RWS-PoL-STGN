#!/bin/sh
# Behavioural tests for the released code. No dataset required.
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/synpol"
python -m unittest discover -s synpol -p 'test_mechanism.py' -v
python -m unittest discover -s synpol -p "test_history.py" -v
python synpol/test_protocol.py && echo "test_protocol: ok"
python synpol/test_decision.py && echo "test_decision: ok"
echo "All tests passed."
