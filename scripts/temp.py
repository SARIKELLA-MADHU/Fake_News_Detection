from backend_core import create_post, share_post, find_source

# use one of your downloaded images
create_post(1, "A", "Breaking shocking news!", "data/images/0.jpg")

share_post(1, "A", "B")

print("Source:", find_source(1))