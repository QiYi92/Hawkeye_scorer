"""Compare Demo16 modes on the same saved RTSP frames, in fresh processes."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from openpyxl import load_workbook


RUNNER = Path(__file__).with_name('run_demo16.py')


def read_run(directory):
    records = [json.loads(line) for line in (directory/'timing.jsonl').read_text().splitlines()]
    summary = records[-1]
    if summary['type'] != 'summary':
        raise ValueError(f'回放未完成：{directory}')
    workbook = load_workbook(directory/'成绩.xlsx', read_only=True)
    try:
        rows = list(workbook.active.values)
    finally:
        workbook.close()
    clips = sorted(path.name for path in directory.glob('*.mp4'))
    return summary, rows, clips


def compare_runs(reference, optimized):
    before, after = [[read_run(path) for path in paths] for paths in (reference, optimized)]
    expected, rows, clips = before[0]
    match = all((summary['media_seconds'], summary['events'], results, videos) ==
                (expected['media_seconds'], expected['events'], rows, clips)
                for summary, results, videos in before + after)
    times = [median(item[0]['elapsed_seconds'] for item in runs) for runs in (before, after)]
    first_results = []
    for runs in (before, after):
        samples = [item[0]['first_result_seconds'] for item in runs if item[0]['first_result_seconds'] is not None]
        first_results.append(median(samples) if samples else None)
    saving = 1 - times[1]/times[0]
    return dict(events_match=match, event_count=len(expected['events']), media_seconds=expected['media_seconds'],
                reference_seconds=times[0], optimized_seconds=times[1], saving=saving,
                reference_first_result_seconds=first_results[0], optimized_first_result_seconds=first_results[1],
                speed_pass=saving >= .35, reference=[item[0] for item in before], optimized=[item[0] for item in after])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--duration', required=True, type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--schp-batch', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--candidate-filter', choices=('off', 'landing'), default='off')
    args = parser.parse_args(argv)
    if args.duration <= 0 or args.repeats <= 0:
        parser.error('时长和重复次数必须为正整数')
    if args.schp_batch > 1 and args.candidate_filter == 'landing':
        parser.error('单人优先复核期间，--schp-batch 需要使用 1')
    args.output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-u', str(RUNNER), '--replay-dir', str(args.source.resolve()),
               '--stream-duration', str(args.duration), '--device', args.device, '--profile']

    def replay(mode, directory, extra=()):
        log_path = args.output/f'{directory}.log'
        print(f'开始 {directory}，日志 {log_path}', flush=True)
        with log_path.open('w') as log:
            subprocess.run([*command, '--analysis-mode', mode, '--output', str((args.output/directory).resolve()), *extra],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        path = args.output/directory
        summary, _, _ = read_run(path)
        if abs(summary['media_seconds'] - args.duration) > 1e-6:
            raise ValueError(f'输入不足 {args.duration} 秒：{path}')
        print(f'完成 {directory}，耗时 {summary["elapsed_seconds"]:.1f} 秒', flush=True)
        return path

    options = ('--schp-batch', str(args.schp_batch), '--candidate-filter', args.candidate_filter)
    if args.schp_batch > 1:
        audit = replay('optimized', 'batch_audit', (*options, '--verify-batch'))
        if read_run(audit)[0]['calls'].get('schp_batch', 0) == 0:
            raise ValueError('验证录像中没有实际运行 SCHP 批量推理')
    runs = {'reference': [], 'optimized': []}
    cached = []
    for index in range(args.repeats):
        trial = [('reference', runs['reference'], ())]
        if args.candidate_filter != 'off':
            trial.append(('cached', cached, ('--schp-batch', str(args.schp_batch))))
        trial.append(('optimized', runs['optimized'], options))
        order = trial if index % 2 == 0 else reversed(trial)
        for label, reports, extra in order:
            mode = 'reference' if label == 'reference' else 'optimized'
            reports.append(replay(mode, f'{label}_{index + 1:02d}', extra))
    report = compare_runs(**runs)
    events_match = report['events_match']
    if cached:
        report['filter_only'] = compare_runs(cached, runs['optimized'])
        events_match = events_match and report['filter_only']['events_match']
    path = args.output/'comparison.json'
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(f'{path}  一致={events_match}  耗时缩短={report["saving"]:.1%}', flush=True)
    return 0 if events_match and report['speed_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
