from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv
import os

load_dotenv()

# source venv/bin/activate   # activating virtual environment

connection_string=os.getenv('connection_string')
container_name = "gemmamodel"  # your container name

# Connect to the storage account
blob_service_client = BlobServiceClient.from_connection_string(connection_string)
container_client = blob_service_client.get_container_client(container_name)

print(f"Blobs inside container '{container_name}':")
blobs = list(container_client.list_blobs())

if not blobs:
    print("⚠️ No blobs found in this container.")
else:
    for blob in blobs:
        print(" -", blob.name)
