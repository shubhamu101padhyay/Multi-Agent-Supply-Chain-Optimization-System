import urllib.request
import re
import ssl
import json
import os
import sys

def download():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    url = 'https://data.mendeley.com/datasets/8gx2fvg2k6/5'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    print("Fetching Mendeley Data page...")
    
    try:
        with urllib.request.urlopen(req, context=ctx) as response:
            html = response.read().decode('utf-8')
            
        # The frontend injects JSON state containing the file details
        state_match = re.search(r'window\.__INITIAL_STATE__\s*=\s*(\{.*?\});', html, re.DOTALL)
        if not state_match:
            print("Could not find INITIAL_STATE in HTML.")
            return

        state = json.loads(state_match.group(1))
        # Navigate the state to find the files
        dataset_id = "8gx2fvg2k6"
        version = "5"
        
        # This is a bit brittle, but Mendeley exposes the API for files:
        api_url = f"https://data.mendeley.com/api/datasets/{dataset_id}/versions/{version}/files"
        print(f"Fetching API: {api_url}")
        
        api_req = urllib.request.Request(api_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(api_req, context=ctx) as api_res:
            files_data = json.loads(api_res.read().decode('utf-8'))
            
        csv_url = None
        for file_obj in files_data:
            if file_obj.get('filename') == 'DataCoSupplyChainDataset.csv':
                # download url is normally in content_details.download_url
                csv_url = file_obj.get('content_details', {}).get('download_url')
                break
                
        if not csv_url:
            print("Could not find DataCoSupplyChainDataset.csv in API response.")
            return
            
        print(f"Downloading from {csv_url} ...")
        
        out_path = os.path.join("data", "DataCoSupplyChainDataset.csv")
        urllib.request.urlretrieve(csv_url, out_path)
        print(f"Successfully downloaded to {out_path}")
        
    except Exception as e:
        print('Error:', e)

if __name__ == "__main__":
    download()
