"""Reuse the existing four-benchmark scorer without changing its scoring rules."""
from __future__ import annotations
import argparse
import ast
import re
import subprocess
from types import SimpleNamespace
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / 'data'



def literal_correct_linear(text, expected):
    # The caller already strips the captured payload before literal_eval.
    # Moving redundant whitespace matching out of the regex is equivalent.
    tags = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    try:
        return ast.literal_eval(tags[-1].strip() if tags else text.rsplit("</think>",1)[-1].strip()) == expected
    except (ValueError, SyntaxError, TypeError):
        return False


_EVALPLUS_SYNTAX_CHECK = None

def code_extract_pruned(text):
    """Same EvalPlus longest-valid-block choice with safe length pruning."""
    lines = text.split("\n")
    counts = [0]
    for line in lines:
        counts.append(counts[-1] + bool(line.strip()))
    best = 0
    pair = (0, 0)
    for i in range(len(lines)):
        if counts[-1] - counts[i] <= best:
            break
        for j in range(i + 1, len(lines)):
            length = counts[j + 1] - counts[i]
            if length <= best:
                continue
            current = "\n".join(lines[i:j + 1])
            if _EVALPLUS_SYNTAX_CHECK(current):
                best = length
                pair = (i, j)
    return "\n".join(lines[pair[0]:pair[1] + 1])

_SCORING_FUNCTION = None

def _score_in_process(item):
    return _SCORING_FUNCTION(item)

class ForkScoringExecutor:
    """Execute the unchanged scorer closure in independent CPU processes."""
    def __init__(self, max_workers=8):
        self.workers = max_workers
        self.pool = None
    def __enter__(self):
        return self
    def map(self, function, iterable):
        global _SCORING_FUNCTION
        _SCORING_FUNCTION = function
        self.pool = multiprocessing.get_context('fork').Pool(self.workers)
        def completed():
            for index, result in enumerate(self.pool.imap(_score_in_process, iterable, chunksize=2),1):
                if index % 100 == 0:
                    print('CPU_CODE_SCORE_PROGRESS',index,flush=True)
                yield result
        return completed()
    def __exit__(self, error_type, error, traceback):
        if self.pool is not None:
            if error_type is None:
                self.pool.close()
            else:
                self.pool.terminate()
            self.pool.join()


def run_code_through_stdin(command, **kwargs):
    if len(command) >= 3 and command[1] == '-c':
        program = command[2]
        bootstrap = "def _l2c_stdin_main():\n import sys\n source=sys.stdin.buffer.read().decode('utf-8')\n namespace=sys.modules['__main__'].__dict__\n del namespace['_l2c_stdin_main']\n exec(compile(source,'<string>','exec'),namespace)\n_l2c_stdin_main()"
        return subprocess.run([command[0], '-c', bootstrap], input=program.encode('utf-8'), **kwargs)
    return subprocess.run(command, **kwargs)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', nargs='+', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=SHARED/'rows.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    module_path = Path(__file__).with_name('scoring_rules.py')
    spec = importlib.util.spec_from_file_location('shared_frozen_benchmark_score', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    module.concurrent = SimpleNamespace(futures=SimpleNamespace(ThreadPoolExecutor=ForkScoringExecutor))
    global _EVALPLUS_SYNTAX_CHECK
    sanitizer = importlib.import_module('evalplus.sanitize')
    _EVALPLUS_SYNTAX_CHECK = sanitizer.syntax_check
    sanitizer.code_extract = code_extract_pruned
    module.subprocess = SimpleNamespace(run=run_code_through_stdin, PIPE=subprocess.PIPE, TimeoutExpired=subprocess.TimeoutExpired)
    module.score(args)
    result = json.loads(args.output.read_text())
    samples = [json.loads(path.read_text()) for path in args.samples]
    result['model_metadata'] = samples[0].get('model_metadata')
    result['model_settings'] = samples[0].get('model_settings')
    result['evaluation_protocol'] = {key: samples[0].get(key) for key in
        ['prompt_format','prompt_rendering','stop_semantics','thinking','tools','max_tokens','attempts']}
    result['scorer_source'] = str(module_path)
    result['execution_transport'] = 'Identical UTF8 code+tests through stdin compiled as <string>; prevents E2BIG; same20s timeout'
    result['cpu_execution'] = 'Original one() with equivalent linear answer-tag extraction; exact longest-block pruning; fork code pool; math in main process'
    result['actual_eval_budget_by_shard'] = [x.get('actual_budget') for x in samples]
    args.output.write_text(json.dumps(result, indent=2) + '\n')

if __name__ == '__main__':
    main()
