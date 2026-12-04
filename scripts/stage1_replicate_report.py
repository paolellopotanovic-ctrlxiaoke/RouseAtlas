"""Expose the sealed independent-trajectory reference beside model scores."""

METRICS = [('rg_w1_A', 'Rg W1 (Å)'), ('ree_w1_A', 'REE W1 (Å)'),
           ('distance_mean_mae_A', '距离均值 MAE (Å)'),
           ('distance_variance_mae_A2', '距离方差 MAE (Å²)')]


def reference_score_rows(reference):
    return [dict(method='OpenMM-replicate-reference', view='replicates_100_'+band,
                 scope='independent_holdout', metric=metric, group_macro_mean=value['mean'],
                 length_band_equal_mean=None, samples=group['proteins'])
            for band, group in reference['by_length'].items()
            for metric, value in group['metrics'].items()]


def replicate_markdown(reference, model_results):
    lines = ['', '封版独立重复轨迹参考：'
             f"{reference['by_length']['all']['proteins']} 条链，每条轨迹 "
             f"{reference['frames_per_trajectory']} 帧；数值为误差均值 [母蛋白 Bootstrap 95% CI]。"
             '各长度分层沿用封版重复轨迹协议。'
             '完整统计见 [封版参考 JSON](benchmark_protocol/replicate_noise_baseline.json)。', '',
             '|长度分层|链数|'+'|'.join(label for _, label in METRICS)+'|',
             '|---|---:|---:|---:|---:|---:|']
    for band, group in reference['by_length'].items():
        cells = []
        for metric, _ in METRICS:
            value = group['metrics'][metric]
            low, high = value['parent_bootstrap_ci95']
            cells.append(f"{value['mean']:.6g} [{low:.6g}, {high:.6g}]")
        lines.append(f"|{band}|{group['proteins']}|"+'|'.join(cells)+'|')
    lines += ['', '模型在 100 条独立重复轨迹靶子上的误差：预测系综为每条链 32 帧，'
              '比值为模型误差均值除以封版重复轨迹差异均值，用作该协议下的经验参考。'
              '各长度分层的模型结果同时写入总 CSV。', '',
              '|模型|链数|指标|模型误差均值|重复轨迹差异均值|比值|',
              '|---|---:|---|---:|---:|---:|']
    for method, result in model_results.items():
        group = result['by_length']['all']
        for metric, label in METRICS:
            value = group['metrics'][metric]
            lines.append(f"|{method}|{group['proteins']}|{label}|{value['mean']:.6g}|"
                         f"{value['replicate_floor_mean']:.6g}|{value['ratio_to_floor']:.6g}|")
    return lines
