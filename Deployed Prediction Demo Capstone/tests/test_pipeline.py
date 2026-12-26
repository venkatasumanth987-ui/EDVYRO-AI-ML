"""Run with: python -m unittest discover -s tests -v"""
import json
import unittest
import joblib
import pandas as pd
import numpy as np
from src.pipeline import ROOT, load_data, split, validate_customer, predict_customer, FEATURES, FEE, score
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=joblib.load(ROOT/"artifacts/churn_pipeline.joblib")
        cls.ref=json.loads((ROOT/"artifacts/reference.json").read_text())
        cls.sample={"region":"North","plan":"Standard","monthly_fee_inr":249,"tenure_months":12,"books_read_last_30d":3,"avg_session_min":18.5,"support_tickets_90d":1,"autopay":"yes","discount_used":"no","app_rating":3.0,"days_since_last_login":6}
    def test_source_and_split(self):
        df=load_data(); Xtr,Xte,ytr,yte=split(df)
        self.assertEqual(len(df),800);self.assertEqual(len(Xtr),640);self.assertEqual(len(Xte),160)
        self.assertTrue(set(Xtr.index).isdisjoint(Xte.index))
        self.assertEqual(int(yte.sum()),49)
        self.assertNotIn("customer_id",Xtr.columns)
    def test_prediction(self):
        output=predict_customer(self.model,self.sample,self.ref)
        self.assertTrue(0<=output["probability"]<=1)
        self.assertEqual(len(output["reasons"]),3)
        self.assertEqual(output["prediction"],int(output["probability"]>=.5))
    def test_missing_values(self):
        result=predict_customer(self.model,{**self.sample,"app_rating":None,"avg_session_min":None},self.ref)
        self.assertTrue(np.isfinite(result["probability"]))
    def test_invalid_values(self):
        for values in [{"app_rating":6},{"days_since_last_login":-1},{"region":"Central"},{"monthly_fee_inr":149},{"tenure_months":1.5},{"tenure_months":49},{"books_read_last_30d":11},{"avg_session_min":43.8},{"support_tickets_90d":5},{"days_since_last_login":52},{"tenure_months":None}]:
            with self.subTest(values=values),self.assertRaises(ValueError):validate_customer({**self.sample,**values})
    def test_reproducible_metrics(self):
        _,Xte,_,yte=split(load_data())
        actual=score(self.model,Xte,yte)
        stored=json.loads((ROOT/"artifacts/metadata.json").read_text())["metrics"]
        self.assertEqual(actual,stored)
    def test_all_original_rows_can_predict(self):
        df=load_data()
        pred=self.model.predict_proba(df[FEATURES])[:,1]
        self.assertEqual(len(pred),800)
        self.assertTrue(np.isfinite(pred).all())
if __name__ == "__main__":unittest.main()
