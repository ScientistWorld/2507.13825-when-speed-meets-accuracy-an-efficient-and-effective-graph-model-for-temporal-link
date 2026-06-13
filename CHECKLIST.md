# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` method-agnostic problem definition
- [x] `briefing/evaluation.md` method-agnostic evaluation protocol
- [x] `briefing/method.md` paper method summary
- [x] `briefing/overview.md` short paper summary

## Scoring
- [x] `scoring/reference.json` with paper-reported targets
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`
- [x] `scoring/EXPERIMENTS.md`
- [x] `python validate.py --reference-only`
- [x] `scoring/scores.json` from a completed run
- [x] `python validate.py --compare`

## Code And Scripts
- [x] Official EAGLE method code in `method/`
- [x] Evaluation parser in `eval/`
- [x] `scripts/download.sh`
- [x] `scripts/method.sh`
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `environment/setup.sh`

## Data
- [x] Verified official Wikipedia CSV URL
- [x] Downloaded `data/downloads/wikipedia/ml_wikipedia.csv`
- [x] Verified official Reddit CSV URL
- [x] Downloaded `data/downloads/reddit/ml_reddit.csv`
- [x] Verified official LastFM CSV URL
- [x] Downloaded `data/downloads/lastfm/ml_lastfm.csv`
- [x] Verified official AskUbuntu CSV URL
- [x] Downloaded `data/downloads/askubuntu/ml_askubuntu.csv`
- [x] Verified official SuperUser CSV URL
- [x] Downloaded `data/downloads/superuser/ml_superuser.csv`
- [x] Verified official Contacts CSV URL
- [x] Downloaded `data/downloads/Contacts/ml_Contacts.csv`
- [x] Verified official WikiTalk CSV URL
- [x] Downloaded `data/downloads/wikitalk/ml_wikitalk.csv`

## Milestones
- [x] `method_runs`
- [x] `core_claim`
- [x] `core_claim_plus`
- [x] `majority`
- [x] `near_complete`
- [ ] `full`
