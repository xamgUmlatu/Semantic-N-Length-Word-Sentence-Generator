# Use an official Python runtime as a parent image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Copy the project files into the container
COPY . .

# Install dependencies
RUN pip install --no-cache-dir .

# Install Ollama
RUN apt-get update && apt-get install -y curl
RUN curl -fSsL https://ollama.com/install.sh | sh

# Run the command to build the database
# This is commented out because the build script requires user interaction if the model is not present.
# RUN python3 scripts/build_database.py

# Expose any ports if your application needs them (e.g., for Ollama)
EXPOSE 11434

# Define the entrypoint for the container
ENTRYPOINT ["nlce"]
