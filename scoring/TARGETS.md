# Targets

## Primary: wikipedia_link_prediction

Tests temporal link prediction on the Wikipedia dynamic graph under the paper's chronological split.

Primary metric: `ap` (higher is better).

Secondary metrics: `mrr` and `hr_at_10` (higher is better).

Constraint metrics: `train_peak_mem_mb` and `infer_peak_mem_mb` (lower is better). These prevent improvements that discard the paper's efficiency requirement.

Run with `bash scripts/reproduce.sh` or evaluate existing artifacts with `bash scripts/evaluate.sh wikipedia`.

## Expansion: reddit_link_prediction

Tests temporal link prediction on the Reddit dynamic graph under the same chronological split and negative-sampling protocol.

Primary metric: `ap` (higher is better).

Secondary metrics: `mrr` and `hr_at_10` (higher is better).

Constraint metrics: `train_peak_mem_mb` and `infer_peak_mem_mb` when reproduced. The paper reports Reddit effectiveness in Table 3 but not Reddit memory in Table 4.

Run with `bash scripts/method.sh reddit` or evaluate existing artifacts with `bash scripts/evaluate.sh reddit`.

## Expansion: lastfm_link_prediction

Tests temporal link prediction on the LastFM user-song dynamic graph under the same chronological split and negative-sampling protocol.

Primary metric: `ap` (higher is better).

Secondary metrics: `mrr` and `hr_at_10` (higher is better).

Constraint metrics: `train_peak_mem_mb` and `infer_peak_mem_mb` when reproduced. The paper reports LastFM effectiveness in Table 3 but not LastFM memory in Table 4.

Run with `bash scripts/method.sh lastfm` or evaluate existing artifacts with `bash scripts/evaluate.sh lastfm`.

## Expansion: askubuntu_link_prediction

Tests temporal link prediction on the AskUbuntu dynamic interaction graph under the same chronological split and negative-sampling protocol.

Primary metric: `ap` (higher is better).

Secondary metrics: `mrr` and `hr_at_10` (higher is better).

Constraint metrics: `train_peak_mem_mb` and `infer_peak_mem_mb` when reproduced. The paper reports AskUbuntu effectiveness in Table 3 but not AskUbuntu memory in Table 4.

Run with `bash scripts/method.sh askubuntu` or evaluate existing artifacts with `bash scripts/evaluate.sh askubuntu`.

## Expansion: superuser_link_prediction

Tests temporal link prediction on the SuperUser dynamic interaction graph under the same chronological split and negative-sampling protocol.

Primary metric: `ap` (higher is better).

Secondary metrics: `mrr` and `hr_at_10` (higher is better).

Constraint metrics: `train_peak_mem_mb` and `infer_peak_mem_mb` when reproduced. The paper reports SuperUser effectiveness in Table 3 but not SuperUser memory in Table 4.

Run with `bash scripts/method.sh superuser` or evaluate existing artifacts with `bash scripts/evaluate.sh superuser`.

## Expansion: contacts_link_prediction

Tests temporal link prediction on the Contacts proximity graph under the same chronological split and negative-sampling protocol.

Primary metric: `ap` (higher is better).

Secondary metrics: `mrr` and `hr_at_10` (higher is better).

Constraint metrics: `train_peak_mem_mb` and `infer_peak_mem_mb` (lower is better). The paper reports Contacts effectiveness and memory in Tables 3 and 4.

Run with `bash scripts/method.sh Contacts` or evaluate existing artifacts with `bash scripts/evaluate.sh Contacts`.

## Expansion: wikitalk_link_prediction

Tests temporal link prediction on the WikiTalk contributor interaction graph under the same chronological split and negative-sampling protocol.

Primary metric: `ap` (higher is better).

Secondary metrics: `mrr` and `hr_at_10` (higher is better).

Constraint metrics: `train_peak_mem_mb` and `infer_peak_mem_mb` (lower is better). The paper reports WikiTalk effectiveness and memory in Tables 3 and 4.

Run with `bash scripts/method.sh wikitalk` or evaluate existing artifacts with `bash scripts/evaluate.sh wikitalk`.
