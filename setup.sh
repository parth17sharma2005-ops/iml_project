#!/bin/bash

# Setup script for Pet Breed and Mood Detection Project
# This script automates the initial setup

echo "=========================================="
echo "Pet Breed & Mood Detection - Setup"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python3 --version
echo ""

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
echo "✓ Virtual environment created"
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip
echo "✓ pip upgraded"
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
echo "✓ Dependencies installed"
echo ""

# Create necessary directories
echo "Creating project directories..."
mkdir -p data/raw
mkdir -p data/processed/breeds
mkdir -p data/processed/moods
mkdir -p models
echo "✓ Directories created"
echo ""

echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Run the demo: python demo.py"
echo "3. Download dataset: python src/data_collection.py"
echo "4. Train models: python src/train_breed_model.py"
echo "5. Launch app: streamlit run app.py"
echo ""
echo "For more information, see QUICKSTART.md"
echo "=========================================="
