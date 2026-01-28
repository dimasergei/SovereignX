import pandas as pd

df = pd.read_csv('logs/backtest_all_strategies.csv')

results = []
for (strat, symbol), group in df.groupby(['strategy', 'symbol']):
    signals = len(group)
    wins = (group['outcome'] == 'TP').sum()
    wr = wins / signals if signals > 0 else 0
    rr = group['rr_ratio'].iloc[0] if 'rr_ratio' in group.columns else 2.0
    ev = (wr * rr) - ((1 - wr) * 1)
    results.append({
        'strategy': strat,
        'symbol': symbol,
        'signals': signals,
        'wins': wins,
        'wr': round(wr * 100, 1),
        'rr': rr,
        'ev': round(ev, 3)
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('ev', ascending=False)

print('=' * 80)
print('TOP 50 STRATEGY + SYMBOL COMBINATIONS BY EV')
print('=' * 80)
print(results_df.head(50).to_string(index=False))

winners = results_df[(results_df['ev'] > 0.10) & (results_df['signals'] >= 50)]
print('\n' + '=' * 80)
print(f'WINNERS (EV > 0.10R AND signals >= 50): {len(winners)}')
print('=' * 80)
if len(winners) > 0:
    print(winners.to_string(index=False))
else:
    print('NONE')

winners.to_csv('logs/backtest_winners_summary.csv', index=False)
print('\nSaved to logs/backtest_winners_summary.csv')