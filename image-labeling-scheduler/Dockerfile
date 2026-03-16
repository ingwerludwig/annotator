# Use a lightweight base image with Python
FROM tiangolo/uvicorn-gunicorn-fastapi:python3.11-slim

# Set the working directory
WORKDIR /app

# Copy the application files
COPY ./ /app

# Install dependencies (if you have any)

# This is important for OpenCV
RUN apt-get update && apt-get install libgl1 libglib2.0-0 -y

# Install the requirements
COPY ./requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Expose the port that your FastAPI app listens on (usually 80)
EXPOSE 80

CMD ["uvicorn", "main:app", "--host=0.0.0.0", "--port=80"]