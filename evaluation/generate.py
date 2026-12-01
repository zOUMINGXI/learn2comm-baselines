"""Frozen Qwen3-8B capability evaluation using one native vLLM engine."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any
ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
SHARED = ROOT / 'data'
MODEL = ROOT / 'models/Qwen3-8B-Base'
COUNTS = {'CruxEval-O': 800, 'MBPP+': 378, 'MATH-500': 500, 'AMC23': 40}
REVISION = '49e3418fbbbca6ecbdf9608b4d22e5a407081db4'

def read_json(path: Path) -> Any:
    return json.loads(path.read_text())

def rows(path: Path) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if Counter(item['benchmark'] for item in items) != COUNTS:
        raise ValueError('Expected frozen 1718-query benchmark allocation')
    if len({item['task_id'] for item in items}) != len(items):
        raise ValueError('Duplicate benchmark task IDs')
    if any(not isinstance(item.get('prompt'), str) for item in items):
        raise ValueError('Every row must retain its frozen string prompt')
    return items

def resolve_model(a: argparse.Namespace) -> dict[str, Any]:
    metadata = {'label': a.label, 'method': a.method, 'seed': a.seed,
                'generation': a.generation, 'model_base': str(a.model_base),
                'adapter': str(a.adapter) if a.adapter else None,
                'raw_base': 'Qwen/Qwen3-8B-Base', 'target_reference_revision': REVISION}
    if a.manifest:
        manifest = read_json(a.manifest)
        if not a.model_key:
            raise ValueError('--manifest requires --model-key')
        item = manifest['models'][a.model_key]
        if (item.get('status') == 'planned' or item.get('enabled') is False) and not a.prepare_only:
            raise ValueError('Manifest model is still planned; freeze actual checkpoint first')
        metadata.update(item)
        metadata['label'] = item.get('label', a.model_key)
        a.model_base = Path(item.get('model_base', a.model_base))
        a.adapter = Path(item['adapter']) if item.get('adapter') else None
        if not a.model_base.is_absolute():
            a.model_base = ROOT / a.model_base
        if a.adapter is not None and not a.adapter.is_absolute():
            a.adapter = ROOT / a.adapter
        a.label = metadata['label']
    if not a.label:
        raise ValueError('--label or a manifest model label is required')
    if metadata['seed'] is not None and metadata['seed'] not in [190321, 190322, 190323]:
        raise ValueError('Capability seed must be one of the three frozen seeds')
    metadata.update(model_base=str(a.model_base), adapter=str(a.adapter) if a.adapter else None)
    return metadata

def model_settings(a: argparse.Namespace) -> dict[str, Any]:
    config_path = a.model_base / 'config.json'
    tokenizer_path = a.model_base / 'tokenizer_config.json'
    generation_path = a.model_base / 'generation_config.json'
    if not config_path.is_file() or not tokenizer_path.is_file():
        if a.prepare_only:
            return {'model_metadata_pending': True, 'path': str(a.model_base)}
        raise FileNotFoundError('Local Qwen3-8B model/tokenizer files are not prepared')
    config = read_json(config_path)
    if config.get('model_type') != 'qwen3' or config.get('hidden_size') != 4096:
        raise ValueError('Requires Qwen3-8B architecture, not 9B backbone')
    tokenizer = read_json(tokenizer_path)
    generation = read_json(generation_path) if generation_path.is_file() else {}
    eos = generation.get('eos_token_id', config.get('eos_token_id'))
    eos_ids = [eos] if isinstance(eos, int) else eos
    if not eos_ids or not all(isinstance(x, int) for x in eos_ids):
        raise ValueError('No usable official generation EOS token IDs')
    result = {'model_type': config['model_type'], 'architectures': config.get('architectures'),
              'native_context': config.get('max_position_embeddings'),
              'config_eos_token_id': config.get('eos_token_id'),
              'generation_config': generation, 'effective_eos_token_ids': eos_ids,
              'tokenizer_eos_token': tokenizer.get('eos_token'),
              'tokenizer_pad_token': tokenizer.get('pad_token'),
              'chat_template_present': bool(tokenizer.get('chat_template')),
              'native_chat_template': str(tokenizer_path),
              'tokenizer_model_max_length': tokenizer.get('model_max_length')}
    source_path = a.model_base / 'model_source.json'
    if not source_path.is_file():
        source_path = MODEL / 'model_source.json'
    result['acquisition_source'] = read_json(source_path) if source_path.is_file() else None
    result['tokenizer_assets_pending'] = not ((a.model_base / 'tokenizer.json').is_file() or ((a.model_base / 'vocab.json').is_file() and (a.model_base / 'merges.txt').is_file()))
    if a.adapter and not (a.adapter / 'adapter_config.json').is_file() and a.prepare_only:
        result['adapter_metadata_pending'] = True
        return result
    if a.adapter:
        adapter = read_json(a.adapter / 'adapter_config.json')
        rank = int(adapter['r'])
        result['lora'] = {'rank': rank, 'max_lora_rank': max(8, 2 ** math.ceil(math.log2(rank))),
                          'base_model_name_or_path': adapter.get('base_model_name_or_path'),
                          'target_modules': adapter.get('target_modules')}
    return result

def encode_prompts(a: argparse.Namespace, items: list[dict[str, Any]]) -> tuple[list[list[int]], Any]:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(a.model_base), local_files_only=True)
    encoded = [tokenizer.encode(tokenizer.apply_chat_template(
        [{'role': 'user', 'content': item['prompt']}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        for item in items]
    if max(map(len, encoded)) + 4096 > a.max_model_len:
        raise ValueError('Prompt plus output exceeds context; no truncation allowed')
    return encoded, tokenizer

def protocol(a: argparse.Namespace) -> dict[str, Any]:
    return {'data': str(a.data), 'metric': 'pass@1', 'temperature': 0,
            'top_p': 1, 'max_tokens': 4096, 'attempts': 1, 'tools': False,
            'thinking': False, 'prompt_format': 'native_Base_ChatML',
            'prompt_rendering': 'unchanged row prompt as user; native chat_template; enable_thinking=False',
            'stop_semantics': 'generation_config EOS IDs, fallback model config; no invented im_end stop',
            'public_comparison': 'Same named base; template/tools/decoding/training may differ from published results',
            'optimizer_steps': 0, 'communication_input': False,
            'evaluation_use': 'public_reporting_only_not_training_selection',
            'engine': 'native_vllm_one_model', 'shard': a.shard, 'shards': a.shards}

def prepare(a: argparse.Namespace, tokenize: bool = True) -> dict[str, Any]:
    all_rows = rows(a.data)
    if a.shards < 1 or not 0 <= a.shard < a.shards:
        raise ValueError('Invalid shard partition')
    selected = all_rows[a.shard::a.shards]
    if not selected:
        raise ValueError('Empty evaluation shard')
    metadata = resolve_model(a)
    settings = model_settings(a)
    result = dict(model=metadata, protocol=protocol(a), model_settings=settings,
                  total_rows=len(all_rows), counts=dict(Counter(x['benchmark'] for x in all_rows)),
                  shard_rows=len(selected), shard_counts=dict(Counter(x['benchmark'] for x in selected)),
                  predictions_created=False, gpu_requested=False)
    if tokenize and not settings.get('model_metadata_pending') and not settings.get('tokenizer_assets_pending'):
        encoded, _ = encode_prompts(a, selected)
        result['prompt_tokens'] = {'min': min(map(len, encoded)), 'max': max(map(len, encoded)),
                                  'sum': sum(map(len, encoded))}
    return result

def generate(a: argparse.Namespace) -> None:
    prepared = prepare(a, tokenize=False)
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    selected = rows(a.data)[a.shard::a.shards]
    if a.smoke_only:
        selected = [dict(benchmark='engineering_smoke', task_id=f'smoke:{i}', prompt=text) for i, text in enumerate(['Return the integer 2.', 'Compute 3 + 4.', 'Return exactly the string hello.', 'What is len([1, 2, 3])?'])]
    encoded, tokenizer = encode_prompts(a, selected)
    settings = prepared['model_settings']
    kwargs = dict(model=str(a.model_base), tokenizer=str(a.model_base),
                  dtype='bfloat16', tensor_parallel_size=a.tensor_parallel_size,
                  gpu_memory_utilization=a.gpu_memory_utilization,
                  max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                  max_num_batched_tokens=a.max_num_batched_tokens,
                  enable_prefix_caching=True, seed=20261130,
                  enable_lora=bool(a.adapter), trust_remote_code=False)
    if a.adapter:
        kwargs['max_lora_rank'] = settings['lora']['max_lora_rank']
    started = time.time()
    engine = LLM(**kwargs)
    initialized = time.time()
    request = LoRARequest(a.label, 1, str(a.adapter)) if a.adapter else None
    sampling = SamplingParams(temperature=0, top_p=1, n=1, max_tokens=32 if a.smoke_only else 4096,
                              ignore_eos=False,
                              stop_token_ids=settings['effective_eos_token_ids'])
    predictions = engine.generate([{'prompt_token_ids': x} for x in encoded],
                                  sampling_params=sampling, lora_request=request, use_tqdm=True)
    finished = time.time()
    if len(predictions) != len(selected):
        raise RuntimeError('Incomplete generation; no benchmark retry is performed')
    results = []
    for item, prediction in zip(selected, predictions):
        if len(prediction.outputs) != 1:
            raise RuntimeError('The frozen protocol allows one response only')
        answer = prediction.outputs[0]
        results.append(dict(benchmark=item['benchmark'], task_id=item['task_id'], text=answer.text,
                            input_tokens=len(prediction.prompt_token_ids),
                            output_tokens=len(answer.token_ids), finish=answer.finish_reason,
                            stop_reason=answer.stop_reason))
    artifact = dict(prepared['protocol'], model=a.label,
                    model_base=str(a.model_base), adapter=str(a.adapter) if a.adapter else None,
                    model_metadata=prepared['model'], model_settings=settings,
                    rows=results, actual_budget={'input_tokens': sum(x['input_tokens'] for x in results),
                    'output_tokens': sum(x['output_tokens'] for x in results), 'queries': len(results),
                    'initialization_seconds': initialized-started, 'generation_seconds': finished-initialized,
                    'total_engine_seconds': finished-started,
                    'engine_gpu_hours_estimate': (finished-started)*a.tensor_parallel_size/3600,
                    'cost_note': 'Engine wall time times TP GPUs; owner cost reported separately'})
    if a.smoke_only:
        artifact.update(scope='engineering_smoke_only_not_benchmark_result', metric=None, max_tokens=32)
    if a.training_cost:
        artifact['training_cost'] = read_json(a.training_cost)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(artifact, indent=2) + '\n')
    print(json.dumps({'output': str(a.output), 'queries': len(results),
                      'actual_budget': artifact['actual_budget']}))

def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=SHARED/'rows.jsonl')
    parser.add_argument('--model-base', type=Path, default=MODEL)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--label')
    parser.add_argument('--method', default='baseline')
    parser.add_argument('--seed', type=int, choices=[190321,190322,190323])
    parser.add_argument('--generation', type=int, default=0)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--model-key')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--training-cost', type=Path)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    parser.add_argument('--gpu-memory-utilization', type=float, default=.85)
    parser.add_argument('--max-num-seqs', type=int, default=32)
    parser.add_argument('--max-num-batched-tokens', type=int, default=8192)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true', help='Four synthetic requests, no benchmark score, 32 output tokens each')
    a = parser.parse_args()
    if not a.prepare_only and not a.output:
        parser.error('--output is required for predictions')
    return a

if __name__ == '__main__':
    args = arguments()
    if args.prepare_only:
        prepared = prepare(args)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(prepared, indent=2) + '\n')
        print(json.dumps(prepared, indent=2))
    else:
        generate(args)
