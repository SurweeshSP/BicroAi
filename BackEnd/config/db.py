import os, pymongo
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

def mongo_conn():
    try:
        myclient = pymongo.MongoClient("mongodb://localhost:27017/")
        mydb = myclient["BicroAi"]  
        print("Connected to HASHDB - mongoDB successfully")
        return mydb
    except Exception as e:
        print("Error mongoDB server:", e)

db = mongo_conn()