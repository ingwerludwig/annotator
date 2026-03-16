## Setting-Up Directories
```
dataset
    named_labels.yaml      [Contains str labels mapping, must be continuous "0","1",...,n]
    images/...              [Supports subfolders]
    labels/default/...      [OPTIONAL, we can put pseudo-labels here]
           <labeler>/...    [This would be automatically added]
```

### Example of `named_labels.yaml`
```yaml
"0": idle-bucket
"1": touched-bucket
```

## Running the Server with Docker
1. Under `docker-compose.yml` change the dataset volume to your actual data path, the sample are for testing purposes only.
2. `docker compose build --no-cache`
3. `docker compose up`
