import pandas as pd
from pathlib import Path


RESULT_DIR = Path(__file__).parent

all_fold = []
for fold, folder in enumerate(RESULT_DIR.iterdir(), 1):
    if not folder.is_dir():
        continue

    fold_df = pd.read_csv(folder / 'result_GINConvNet_cnn_concat_GDSC_seed42.csv')
    fold_df.insert(loc=0, column='fold', value=fold)
    all_fold.append(fold_df)

result_df = pd.concat(all_fold, ignore_index=True)

numeric_cols = [col for col in result_df.columns if col != 'fold']

mean_row = result_df[numeric_cols].mean()
mean_row['fold'] = 'mean'

std_row = result_df[numeric_cols].std()
std_row['fold'] = 'std'

summary_df = pd.concat([result_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
summary_df.to_csv(RESULT_DIR / 'result_summary.csv', index=False, encoding='utf-8-sig')
