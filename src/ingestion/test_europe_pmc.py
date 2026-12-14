
import requests

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

params = {
    "query": 'TITLE_ABS:"type 2 diabetes" AND TITLE_ABS:metformin AND OPEN_ACCESS:Y',
    "format": "json",
    "resultType": "core",
    "pageSize": 5
}

response = requests.get(BASE_URL, params=params, timeout=30)
response.raise_for_status()

data = response.json()

print("Total matching articles:", data["hitCount"])

for article in data["resultList"]["result"]:
    print("-" * 60)
    print("Title:", article.get("title"))
    print("PMID:", article.get("pmid"))
    print("PMCID:", article.get("pmcid"))
    print("DOI:", article.get("doi"))
    print("Year:", article.get("pubYear"))
    print("Open Access:", article.get("isOpenAccess"))
