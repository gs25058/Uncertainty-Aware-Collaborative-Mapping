#!/usr/bin/env python3
"""Aggregate all completed map-only audits without hiding missing cases."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cases=[f'scene{s}_seed0_{c}_entry' for s in (0,1,4,8) for c in ('clean','strong')]
    missing=[c for c in cases if not (a.root/c/'diagnosis.json').exists()]
    if missing:
        raise SystemExit(f'Incomplete audit; missing {missing}')
    a.out.mkdir(parents=True,exist_ok=True)
    runs=[];goals=[]
    for case in cases:
        d=json.loads((a.root/case/'diagnosis.json').read_text())
        rows=d['positive_bundles']
        runs.append(dict(case=case,candidates=len(d['candidate_pool']),
            uncertain_goals=sum(g['verdict']=='unverified' for g in d['goals']),
            potential_routes=d['model_stats']['potential_routes']['goals_with_value_only_path'],
            repairable_body_nodes=d['model_stats']['repairable_body_nodes'],
            ideal_body_goals=len(d['ideal_body_upper']),all_view_goals=len(d['all_view_upper']),
            **{f'positive_{k}':d['counts'].get(str(k),{}).get('positive',0) for k in (1,2,3)},
            complementary_bundles=sum(bool(r['complementary_targets']) for r in rows),
            reservation_witnesses=sum(r['schedule']['found'] for r in rows),
            wall_seconds=d['wall_seconds']))
        for g in d['goals']:
            goals.append(dict(case=case,**g))
    for name, rows in [('runs',runs),('goals',goals)]:
        with (a.out/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    table=['| 사례 | 미확인 목표 | 잠재 경로 | 보완 가능 body 노드 | 이상 body로 완성 | 24후보 합집합 | 단일/쌍/삼중 양수 | 예약 가능 최소 조합 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in runs:
        table.append(f"| {r['case']} | {r['uncertain_goals']} | {r['potential_routes']} | {r['repairable_body_nodes']} | {r['ideal_body_goals']} | {r['all_view_goals']} | {r['positive_1']}/{r['positive_2']}/{r['positive_3']} | {r['reservation_witnesses']} |")
    no_path=sum(g['verdict']=='unverified' and g['potential_path_nodes']==0 for g in goals)
    support=sum(g['missing_support_nodes'] for g in goals)
    contact=sum(g['failed_contact_nodes'] for g in goals)
    complementary = sum(r['complementary_bundles'] for r in runs)
    ideal_cases = sum(r['ideal_body_goals'] > 0 for r in runs)
    witnesses = sum(r['reservation_witnesses'] for r in runs)
    conclusion = (
        '현재 후보와 body 보완 범위에서 관측을 묶어야만 생기는 완성 기회는 발견되지 않았다. '
        '따라서 이 상태들에서는 bundle 선택기만 붙여 유효 경로가 크게 늘어날 근거가 없다. '
        '다음 개발 우선순위를 발판·접촉 증거 및 입구–목표 연결을 여는 후보/선행 관측으로 옮긴다.'
        if complementary == 0 else
        '관측을 묶어야만 생기는 기회가 확인됐다. 예약 가능한 최소 조합을 대상으로 실제 관측 후 증거 변화와 폐루프 성능을 검증한다.')
    text=f'''# 기존 체크포인트의 관측 조합 진단

2026-11-17. 8/8개 개발 사례 완료. 새 비행·촬영 없이 180초 관측 지도와 실제 기체 상태를 사용했다. 표의 미확인 수는 기존 Human의 계획용 판정이며, 논문용 전체 목표영역 차단 재평가와 구별한다.

{chr(10).join(table)}

## 결과에 따른 다음 결정

{conclusion}

이상 body 가정으로 양수가 되는 사례는 **{ideal_cases}/8**, 전체 후보 합집합의 양수 목표 수 합계는 **{sum(r['all_view_goals'] for r in runs)}**, 보완적인 pair/triple 수 합계는 **{complementary}**, 예약 일정을 찾은 최소 조합 수는 **{witnesses}**다. 예약 조합 수는 목표 수나 실제 유효 경로 수가 아니다.

이는 180초의 고정된 상태와 현재 completion 모형의 진단이다. 더 이른 시각부터 달라진 후보를 탐색하거나 발판을 추가로 발견하면 결과가 달라질 수 있다. 신규 정책의 일반 성능이나 최종 유효율 변화는 이번 작업에서 측정하지 않았다.

## 진단의 의미

- 잠재 경로는 현재 확인된 입구 성분에서 출발하는 기존 bounded route search가 찾은 경로다. 실제 통과 가능한 경로라는 뜻은 아니다.
- 이상 body는 기존 completion 정책이 보완 대상으로 인정한 모든 미확인 몸 셀을 확인한다고 가정한 계획 모형 내 진단이다. 발판·접촉 실패·관측되지 않은 경로와 노드 예산은 그대로다.
- 후보 합집합은 모든 시점의 예측을 max로 합친 낙관적 가시성이다. 24개 모두를 시간 내 실행할 수 있다는 주장이 아니다.
- 합집합 값이0이면 어떤 부분집합도 양수가 될 수 없으므로 단일24개, 쌍276개, 삼중2024개를 단조성으로 가지치기한다. 이 경우 조합별 반복 평가나 실제 예약 검사를 실행했다고 세지 않는다.
- 양수 조합이 있다면 기존 이동·예약 탐색으로 드론 배정과 방문 순서를 검사한다. 진행 중 작업을 유지하고 이동·대기·6초 촬영을32초 예산에 포함한다. 이미 더 작은 조합으로 양수인 동일 목표의 상위 조합은 예약 검사에서 제외했다. 발견된 schedule은 현재 지도·유지된 기존 궤적을 전제로 한 계획상의 실행 예시이며, 실패는 불가능성 증명이 아니다. 실제 센서의 증거 확보를 보장하지 않는다.

미확인 목표 중 value-only 잠재 경로가 없는 목표–실행 쌍은 **{no_path}개**다. 선택된 잠재 경로 노드의 부족 support 합계는 **{support}**, 접촉 조건 실패 합계는 **{contact}**다. 같은 노드가 여러 목표 경로에 겹칠 수 있어 이 합계는 고유 voxel/노드 수가 아니다. 대각 모서리는 completion 연결성 검사에서 별도로 포함된다.

[사례별 CSV](runs.csv), [목표별 CSV](goals.csv). 원시 `diagnosis.json`에는 checkpoint commit, 지도 배열 해시, 후보 목록/해시, 목표별 부족 증거, 양수 조합과 예약 결과가 있다. `predictions.npz`에 점 좌표와 후보별 예측 벡터를 저장했다.

## 재현

```bash
EXTERNAL_OBSERVATION_DIR=/src/gs25058/cr_RNE/external_observation_20261105 \\
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
/src/gs25058/miniconda3/envs/covor/bin/python scripts/explore/diagnose_entry_bundles.py \\
  --out results/entry_bundles_reproduce
python3 scripts/explore/report_entry_bundles.py \\
  --root results/entry_bundles_reproduce --out reports/entry_bundles_reproduce
```

지도 배열을 checkpoint의 저장 해시와 대조했고, checkpoint 파일 자체도 commit의 SHA256과 대조했다. 부모 출력은 변경하지 않는다. 현재 구현·설정으로 180초 시점 후보를 재생성한 진단이며 역사적 분기의 첫 추가 tick 후보와 동일하다고 주장하지 않는다. 센서 frame·참 형상 파일을 열지 않았다. runtime pickle의 평가 이력은 역직렬화되지만 계획 입력으로 사용하지 않았다.
'''
    (a.out/'RESULTS.md').write_text(text)
    print(json.dumps(runs,indent=2))


if __name__=='__main__':main()
