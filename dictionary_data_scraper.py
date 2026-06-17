""" # BETER ASYNC IMPLEMENTATION
async def Asyncrunner(self):
    async with aiohttp.ClientSession() as session:  # One session
        tasks = [Workers.AsyncWorker().scrape(session, url) for url in full_domain]
        results = await asyncio.gather(*tasks)
        return results

"""


import os
import re
import sys
import argparse
import joblib
import logging
import requests
import threading
import queue
import asyncio
import aiohttp
import scrapy
import json
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Tuple, Optional, Any
from bs4 import BeautifulSoup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("Starting Application")

class Config:
    seed_url = "https://oxfordlearnersdictionaries.com/definition/english/"
    depth = 2
    max_threads = 10
    max_workers = 5
    semaphore = 10
    max_links = 3000
    max_rows = 6
    columns = ["id", "word", "meaning", "source", "relation", "p.t.s"]
    output_file = "data.json"
    output_format = "json"
    parser_type = "lxml"
    words_file = "all.txt"
    model_name = "model.joblib"
    save_model = True
    mode = "async"
    mode_process = "bs4htmlparser"
    mode_chart = "plot"
    remove_tags = ["script", "style"]
    timeout = 5
    runner = "async"
    
logging.info("Config initialized")

def load_words():
    with open(Config.words_file, "r") as r:
        content = r.read().splitlines()
    return content

class Workers:
    def __init__(self, mode):
        self.mode = mode
        
    class AsyncWorker:
        def __init__(self, timeout=Config.timeout, semaphore=Config.semaphore, max_links=Config.max_links):
            self.timeout = timeout
            self.semaphore = asyncio.Semaphore(semaphore)
            self.max_links = max_links
            
        async def scrape(self, session, url):
            
            try:
                async with asyncio.timeout(Config.timeout):
                    async with self.semaphore:
                        async with session.get(url) as response:
                            res = await response.text()
                            
                            fixed_data = {
                                "url": url,
                                "content": f"{res}"
                                }
                    
                            return fixed_data
            except TimeoutError:
                return f"Failed {url}"
                
    class ThreadedWorker:
        def __init__(self, timeout=Config.timeout, words_file=Config.words_file, max_links=Config.max_links):
            self.timeout = timeout
            self.words_file = words_file
            self.max_links = max_links
            
        def scrape(self, url):
            
            try:
                r = requests.get(url, timeout=Config.timeout)
                
                fixed_data = {
                    "url": url,
                    "content": f"{r.text}"
                    }
                
                return  fixed_data
            except TimeoutError:
                return f"Failed {url}"
            
    class ThreadedQueuedWorker:
        def __init__(self, seed_url, timeout=Config.timeout, words_file=Config.words_file, max_workers=Config.max_workers, max_links=Config.max_links):
            self.seed_url = seed_url
            self.timeout = timeout
            self.words_file = words_file
            self.max_workers = max_workers
            self.max_links = max_links
            
        def scrape(self, url, word):
            pass

    # Self dependent class, doesn't correspond with the workers
    class ScrapySpiderWorker(scrapy.Spider):
        name = "word"

        allowed_domains = ["oxfordlearnersdictionaries.com"]

        start_urls = [Config.seed_url]

        custom_settings = {
            "DEPTH_LIMIT": Config.depth
        }

        def parse(self, response):

            self.logger.info(
                f"Visited: {response.url}"
            )

            title = response.css("title::text").get()

            yield {
                "url": response.url,
                "title": title
            }

            links = response.css("a::attr(href)").getall()

            for link in links:
                yield response.follow(
                    link,
                    callback=self.parse
                )
            
class ProcessData:
    def __init__(self, mode):
        self.mode = mode
        
    class Bs4Parser:
        def __init__(self, dict_data, parser_type):
            self.dict_data = dict_data
            self.parser_type = parser_type
            
        def parse(self):
            if self.parser_type == "html.parser":
                soup = BeautifulSoup(self.dict_data, "html.parser")
                
                for tag in soup.find_all("p"):
                    data = tag.get_text(strip=True)
            else:
                soup = BeautifulSoup(self.dict_data, "lxml")
                
                for element in soup(Config.remove_tags):
                    element.decompose()
                for tag in soup.find_all("p"):
                    data = tag.get_text(strip=True)
                    
                    yield data

    class RegexParser:
        def __init__(self, dict_data):
            self.dict_data = dict_data
            
        def parse(self):
            parser = re.findall(r"\S+\.\S+", self.dict_data)
            
            yield parser
            
            
class ProcessnClassify:
    def __init__(self, df_dict_data, columns=Config.columns, output_file=Config.output_file):
        self.df_dict_data = df_dict_data
        self.columns = columns
        self.output_file = output_file
        
    def processor(self, df):
        df = pd.DataFrame(self.df_dict_data, columns=self.columns)
        logging.info("Prepared the Dataset")
        
        return self
    
    def cleaner(self, df):
        return self
    
    def store(self, df):
        if Config.output_format == "json":
            df.to_json(self.output_file)
            logging.info(f"Saved to {Config.output_format}")
        elif Config.output_format == "csv":
            df.to_csv(self.output_file)
            logging.info(f"Saved to {Config.output_format}")
        else:
            logging.error(f"Cannot save with  this format {Config.output_format}")
            
        return self
    
    def classify_data(self, df):
        """WORKFLOW:
        Classifies the scraped data and tests its accuracy
        """
        X_train, X_test, Y_train, Y_test = train_test_split(
            df["word"],
            df["meaning"],
            test_size=0.2,
            random_state=42
        )
        
        model = Pipeline([
            ("vectorizer", TfidfVectorizer(ngram_range=(1,3), stop_words="english")),
            ("clf", LogisticRegression(max_iter=500))
        ])
        
        model.fit(X_train, Y_train)
        preds = model.predict(X_test)
        
        print(f"accuracy: {accuracy_score(Y_test, preds)}")
        print(classification_report(Y_test, preds))
        
        # Run some tests
        logging.info("testing the dataset...")
        prediction1 = model.predict(["sophisticated"])[0]
        prediction2 = model.predict(["aisle"])[0]
        prediction3 = model.predict(["grammer"])[0]
        
        print(f"Q: sophisticated\nA: {prediction1}")
        print(f"Q: aisle\nA: {prediction2}")
        print(f"Q: grammer\nA: {prediction3}")
        
        if Config.save_model == True:
            joblib.dump(model, Config.model_name)
            logging.info("Saved the model")
        else:
            logging.info("Done classifying")
            
class Runner:
    def __init__(self, runner=Config.runner):
        self.runner = runner
        
    async def Asyncrunner(self):
        seed_url = Config.seed_url
        words = load_words()
        
        full_domain = []
        for word in words:
            full_url = seed_url + word + f"?q={word}"
            full_domain.append(full_url)
    
        tasks = []
        
        for url in full_domain:
            async with aiohttp.ClientSession() as session:
                content = await Workers.AsyncWorker().scrape(session, url)
        
                asyncio.gather(*tasks)
            
    def Threadingrunner(self):
        seed_url = Config.seed_url
        words = load_words()
        
        full_domain = []
        for word in words:
            full_url = seed_url + word + f"?q={word}"
            full_domain.append(full_url)
            
        tasks = []
        
        for url in full_domain:
            target = Workers.ThreadedWorker()
            t = threading.Thread(target=target.scrape, args=(url,))
            t.start()
            tasks.append(t)
            
        for t in tasks:
            t.join()

run = Runner()
