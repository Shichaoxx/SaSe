"""Score a registered AppWorld matrix from its host traces and independent official score files."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean


def accepted_next(trace):
    calls=sorted({e['call'] for e in trace if e['kind']=='tool'})
    if not calls:
        return None
    after=calls[0]+1
    tools=[e for e in trace if e['kind']=='tool' and e['call']==after]
    return bool(tools[0]['ok']) if len(tools)==1 else None


def later_feedback(trace, retrieval):
    decision = retrieval.get('decision') or {}
    first = decision.get('first_round_feedback')
    boundary = decision.get('feedback_ids') or []
    if first not in ('inspect', 'repair', 'verify') or not boundary:
        return None
    tools = [event for event in trace if event['kind'] == 'tool']
    feedback = retrieval.get('events') or []
    if len(feedback) != len(tools) or boundary != [e.get('id') for e in feedback[:len(boundary)]]:
        return None
    next_calls = {event['call'] for event in trace
                  if event['kind'] == 'model' and event.get('upstream_status') == 200}
    rounds = defaultdict(set)
    for index, (tool, event) in enumerate(zip(tools, feedback)):
        if (event['operation'], event['ok']) != (tool['operation'], tool['ok']):
            return None
        if index >= len(boundary) and tool['call'] + 1 in next_calls:
            rounds[tool['call']].add(event['feedback'])
    # Use the frozen single-state rule. Mixed rounds provide no unique actionable state.
    states = {next(iter(values)) for values in rounds.values() if len(values) == 1}
    return first, states.intersection(('inspect', 'repair', 'verify')) - {first}


def inspect_trial(folder,row):
    official=json.loads((folder/'world/score.json').read_text())
    if official!=row['result']['result'] or official['task_id']!=row['task_id']:
        raise ValueError(f'official score mismatch at {folder}')
    if type(official['success']) is not bool:
        raise ValueError(f'expected a binary official task score at {folder}')
    trace=row['trace']
    calls=[e for e in trace if e['kind']=='model']
    if row['model_calls']!=len(calls):
        raise ValueError(f'model call count disagrees with trace at {folder}')
    completed=bool(calls and any(e.get('upstream_status')==200 for e in calls) and not row['timeout']
               and not row['upstream_failures'] and not row['tool_failures'] and
               (row['limit_hit'] or (row['host_exit']==0 and not any(
                    row.get('host_completion',{}).get(k) for k in ('failed','interrupted')))))
    if row['host']=='pi' and not row['limit_hit']:
        # JSON 模式的退出码不足以区分宿主错误。 / Inspect Pi's actual terminal assistant event.
        terminal=(row.get('pi_terminal') or {}).get('stop_reason')
        completed=completed and terminal in ('stop','length')
    if row['host']=='hermes' and not row['limit_hit']:
        completed=completed and row.get('host_completion',{}).get('completed') is True
    decision=(row.get('retrieval') or {}).get('decision') or {}
    observed=[e for e in calls if e.get('hint_sha256') and e.get('upstream_status')==200]
    if len(observed)>1 or any(e['hint_sha256']!=decision.get('body_sha256') for e in observed):
        raise ValueError(f'unmatched model-facing hint at {folder}')
    return dict(final=official['success'] if completed else None,official=official['success'],
                checks=official['num_tests'],passed=official['pass_count'],local=accepted_next(trace),
                model_calls=len(calls),exposed=bool(observed),skill=decision.get('selected_skill'),
                valid=completed,submitted=row['completed_by_api'],exhausted=row['limit_hit'],
                delivered_hash=observed[0]['hint_sha256'] if observed else None,
                later_feedback=later_feedback(trace, row.get('retrieval') or {}))


def report(root):
    plan=json.loads((root/'plan.json').read_text())
    tasks=plan['task_ids'] if 'task_ids' in plan else plan['tasks']
    schedules=plan['schedules']
    data={}
    total=sum(len(rows) for rows in schedules.values())
    details=['# AppWorld dev 同题对照','',
             '使用官方初始世界和逐题评分器。每次会话只开放 list、describe 和 call 三种结构化操作。每题最多 16 次模型请求。原生、静态和动态策略分别使用原宿主、只按初始目标选技能、按首轮工具反馈选技能。','',
             '| 模型 / 宿主 | 策略 | 已运行 / 计划 | 官方整题通过 / 已评分 | 整题通过 / 可比较 | 运行证据缺失 | 请求侧观察到技能 | 下次单个工具操作有效 / 可判定 | 主动提交完成 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for model,rows in schedules.items():
        for task,host,arm in rows:
            folder=root/model/f'{task}-{host}-{arm}'
            path=folder/'result.json'
            if not path.is_file(): continue
            row=json.loads(path.read_text())
            if (row['arm'],row['host'],row['task_id'])!=(arm,host,task):
                raise ValueError('mismatched host record at '+str(folder))
            data[model,host,arm,task]=inspect_trial(folder,row)
        for host in ('pi','hermes'):
            for arm in plan['arms']:
                cells=[data[model,host,arm,k] for k in tasks if (model,host,arm,k) in data]
                valid=[c for c in cells if c['final'] is not None]
                local=[c for c in valid if c['local'] is not None]
                details.append(f"| {model} / {host} | {arm} | {len(cells)}/{len(tasks)} | {sum(c['official'] for c in cells)}/{len(cells)} | {sum(c['final'] for c in valid)}/{len(valid)} | {len(cells)-len(valid)} | {sum(c['exposed'] for c in cells)} | {sum(c['local'] for c in local)}/{len(local)} | {sum(c['submitted'] for c in cells)} |")
    details+=['','## 同题差值','',
        '| 模型 / 宿主 | 动态减对照 | 可比较 | 终局胜 / 平 / 负 | 终局百分点差 | 接口由无效转有效时，终局胜 / 平 / 负 |',
        '| --- | --- | ---: | --- | ---: | --- |']
    for model in schedules:
        for host in ('pi','hermes'):
            for control in ('catalog_static','native'):
                pairs=[(data.get((model,host,control,k)),data.get((model,host,'catalog_dynamic',k))) for k in tasks]
                dif=[];flip=[]
                for a,b in pairs:
                    if not a or not b or a['final'] is None or b['final'] is None: continue
                    delta=int(b['final'])-int(a['final'])
                    dif.append(delta)
                    if a['local'] is False and b['local'] is True: flip.append(delta)
                def wins(xs):
                    return ' / '.join(str(xs.count(d)) for d in (1,0,-1))
                pp=f'{100*mean(dif):+.1f}' if dif else '—'
                details.append(f'| {model} / {host} | {control} | {len(dif)} | {wins(dif)} | {pp} | {wins(flip)} |')
    details+=['','## 静态与动态是否实际改变了技能','',
        '| 模型 / 宿主 | 同题终局可比较 | 两侧皆投递且正文相同 | 两侧皆投递且正文不同 | 至少一侧没有投递 | 正文不同的配对，动态终局胜 / 平 / 负 |',
        '| --- | ---: | ---: | ---: | ---: | --- |']
    for model in schedules:
        for host in ('pi','hermes'):
            same=absent=0
            changed=[]
            for task in tasks:
                a=data.get((model,host,'catalog_static',task)); b=data.get((model,host,'catalog_dynamic',task))
                if not a or not b or a['final'] is None or b['final'] is None: continue
                if not a['delivered_hash'] or not b['delivered_hash']: absent+=1
                elif a['delivered_hash']==b['delivered_hash']: same+=1
                else: changed.append(int(b['final'])-int(a['final']))
            contrast=' / '.join(str(changed.count(d)) for d in (1,0,-1))
            details.append(f'| {model} / {host} | {same+absent+len(changed)} | {same} | {len(changed)} | {absent} | {contrast} |')
    details+=['','## 请求中的候选技能和下一步工具反馈','',
        '| 模型 / 宿主 | 策略 | 实际投递的技能 | 下一工具操作有效后的整题成功 | 下一工具操作无效后的整题成功 |',
        '| --- | --- | --- | ---: | ---: |']
    for model in schedules:
        for host in ('pi','hermes'):
            for arm in plan['arms']:
                records=[r for (m,h,a,_),r in data.items() if (m,h,a)==(model,host,arm)]
                choices=Counter(r['skill'] for r in records if r['exposed'])
                display='，'.join(f"{name} × {n}" for name,n in sorted(choices.items())) or '—'
                rates=[]
                for state in (True,False):
                    known=[r for r in records if r['local'] is state and r['final'] is not None]
                    rates.append(f"{sum(r['final'] for r in known)}/{len(known)}" if known else '—')
                details.append(f"| {model} / {host} | {arm} | {display} | {rates[0]} | {rates[1]} |")
    details+=['','## 首次选技之后的状态变化','',
              '取动态组完成且能对齐的轨迹。逐轮核对账本与工具轨迹，只计有下一次成功模型请求、且同一轮反馈指向单一状态的机会。每题在每列最多计一次。','',
              '| 模型 / 宿主 | 可核对 / 已完成 | 首次状态 | 后续出现不同状态 | 后续首次需要修正调用 |',
              '| --- | ---: | --- | ---: | ---: |']
    for model in schedules:
        for host in ('pi','hermes'):
            complete=[r for (m,h,a,_),r in data.items() if (m,h,a)==(model,host,'catalog_dynamic') and r['valid']]
            observed=[r['later_feedback'] for r in complete if r['later_feedback'] is not None]
            firsts=Counter(first for first,_ in observed)
            names='，'.join(f'{k} × {n}' for k,n in sorted(firsts.items())) or '—'
            changed=sum(bool(states) for _,states in observed)
            repair=sum('repair' in states for _,states in observed)
            details.append(f'| {model} / {host} | {len(observed)}/{len(complete)} | {names} | {changed} | {repair} |')
    details+=['','这些计数描述首次投递后模型实际遇到的状态。后续机会没有分配额外技能，其干预收益需要单独的同题实验。','',
              f'当前归档 {len(data)}/{total} 次。原始已评分任务按官方 TestTracker.success 计。运行中断或基础设施错误保留原始分数，并从可比较分母中单列。已到预定调用预算的任务按当时世界状态评分。次步指标只覆盖首个工具轮之后立即产生一个实际工具操作的回复，该指标以到达官方 worker 的调用为准。宿主提前拒绝的并行兄弟调用不可见。API 接受调用不能证明该调用推进了用户目标。每个模型、宿主的任务数量有限，结果只覆盖所选 dev 子集。','',
              '[预登记任务、依赖与源码哈希](plan.json) · [AppWorld 官方说明](https://github.com/StonyBrookNLP/appworld)']
    text='\n'.join(details)+'\n'
    target=root/'report.md'
    tmp=target.with_suffix('.md.tmp')
    tmp.write_text(text);tmp.replace(target)
    return len(data),total


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    print(report(a.root))
