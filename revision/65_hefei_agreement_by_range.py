"""Revision: Hefei agreement (bias, MAE, share within 1 m/s) by measured cfPWV range; out-of-fold ridge, 10 x 10-fold CV."""
import sys; sys.argv=["x","res"]
src=open(__file__.replace("65_hefei_agreement_by_range.py","64_hefei_primary_age_range.py")).read(); exec(src[:src.index("rows = []\nDEMO")])
H = screen(hef, "vivo").reset_index(drop=True); y = H.y.values; DEMO = ["age", "sex", "height", "weight", "bmi"]
def oof(cols):
    P = np.zeros((10, len(H)))
    for rep in range(10):
        for tr, te in KFold(10, shuffle=True, random_state=rep).split(H):
            P[rep, te] = pipe(LEARN["ridge"]()).fit(H.loc[tr, cols].values, y[tr]).predict(H.loc[te, cols].values)
    return P.mean(0)   # participant-level prediction: mean over the 10 repeats
lab = ["<8", "8 to <10", "10 to <12", ">=12"]; cat = pd.cut(H.y, [0, 8, 10, 12, 99], right=False, labels=lab)
rows = []
for name, cols in [("demographics", DEMO), ("demographics + wrist PPG", DEMO + F5)]:
    e = oof(cols) - y
    for c in lab + ["all"]:
        m = (cat == c).values if c != "all" else np.ones(len(H), bool)
        k = int((np.abs(e[m]) <= 1).sum())
        rows.append(dict(model=name, cfPWV=c, n=int(m.sum()), bias=e[m].mean(), MAE=np.abs(e[m]).mean(), within_1_n=k, within_1=k / m.sum()))
R = pd.DataFrame(rows); print(R.round(2).to_string(index=False)); R.to_csv("d14_hefei_by_range.csv", index=False)
