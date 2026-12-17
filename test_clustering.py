import pandas as pd
import pytest
from src.clustering import generate_customers,validate_data,evaluate
def test_40000_records(): assert len(generate_customers(40000,42))==40000
def test_k_search(): 
 rows,best,_=evaluate(generate_customers(150,42),2,4,42,100)
 assert len(rows)==3 and best in (2,3,4)
def test_empty():
 with pytest.raises(ValueError): validate_data(pd.DataFrame())
def test_duplicate_id():
 d=generate_customers(100,42); d.loc[1,"customer_id"]=d.loc[0,"customer_id"]
 with pytest.raises(ValueError): validate_data(d)
def test_negative_spend():
 d=generate_customers(100,42); d.loc[0,"total_spend"]=-1
 with pytest.raises(ValueError): validate_data(d)
def test_bad_rating():
 d=generate_customers(100,42); d.loc[0,"avg_rating"]=6
 with pytest.raises(ValueError): validate_data(d)
def test_bad_discount():
 d=generate_customers(100,42); d.loc[0,"discount_order_rate"]=1.2
 with pytest.raises(ValueError): validate_data(d)
def test_missing_column():
 d=generate_customers(100,42).drop(columns=["avg_distance_km"])
 with pytest.raises(ValueError): validate_data(d)
def test_bad_k():
 with pytest.raises(ValueError): evaluate(generate_customers(100,42),1,3,42,50)
def test_too_small_generation():
 with pytest.raises(ValueError): generate_customers(20,42)
