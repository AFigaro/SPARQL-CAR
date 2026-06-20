import json
import logging
import os
from SPARQLWrapper import SPARQLWrapper, JSON

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ENDPOINT_URL = "http://localhost:8890/sparql"
OUTPUT_PATH = "kg_profiles/dbpedia_schema.json"

QUERIES = {
    "classes": """
        SELECT DISTINCT ?uri ?label WHERE {
            ?uri a owl:Class .
            ?uri rdfs:label ?label .
            FILTER (LANG(?label) = 'en')
        }
    """,
    "properties": """
        SELECT DISTINCT ?uri ?label WHERE {
            { ?uri a rdf:Property } UNION { ?uri a owl:ObjectProperty } UNION { ?uri a owl:DatatypeProperty }
            ?uri rdfs:label ?label .
            FILTER (LANG(?label) = 'en')
        }
    """
}

def build_schema():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    
    sparql = SPARQLWrapper(ENDPOINT_URL)
    sparql.setReturnFormat(JSON)
    
    profile = {
        "classes": [],
        "properties": [],
        "entities": [] # Entities will be dynamic, but keeping Key for compatibility
    }
    
    for key, query in QUERIES.items():
        logger.info(f"Fetching {key} from Virtuoso...")
        try:
            sparql.setQuery(query)
            results = sparql.query().convert()
            
            for row in results["results"]["bindings"]:
                profile[key].append({
                    "uri": row["uri"]["value"],
                    "label": row["label"]["value"]
                })
            
            logger.info(f"Found {len(profile[key])} {key}")
            
        except Exception as e:
            logger.error(f"Failed to fetch {key}: {e}")
            
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)
        
    logger.info(f"Schema profile saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    build_schema()
