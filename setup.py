"""
Setup script for installing the crypto trading system.
"""

import subprocess
import sys
import os
from pathlib import Path


def install_requirements():
    """Install required packages."""
    print("Installing required packages...")
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False


def setup_environment():
    """Setup environment configuration."""
    print("Setting up environment...")
    
    # Copy .env.example to .env if it doesn't exist
    if not Path(".env").exists():
        if Path(".env.example").exists():
            import shutil
            shutil.copy(".env.example", ".env")
            print("✅ Created .env file from template")
        else:
            print("⚠️  .env.example not found")
    else:
        print("✅ .env file already exists")
    
    # Create required directories
    directories = [
        "logs",
        "data/raw",
        "data/processed", 
        "data/models"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        
    print("✅ Created required directories")


def check_python_version():
    """Check if Python version is compatible."""
    print("Checking Python version...")
    
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        return False
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} is compatible")
    return True


def display_next_steps():
    """Display next steps for the user."""
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next Steps:")
    print("1. Edit .env file with your API keys and configuration")
    print("2. For paper trading (recommended for testing):")
    print("   - Set PAPER_TRADING=true in .env")
    print("   - Set BINANCE_TESTNET=true in .env")
    print("3. Run the system:")
    print("   python main.py")
    print("4. Access the dashboard:")
    print("   streamlit run dashboard_main.py")
    print("5. API will be available at:")
    print("   http://localhost:8000")
    print("\n⚠️  Important Security Notes:")
    print("- Never commit real API keys to version control")
    print("- Start with paper trading before using real funds")
    print("- Review risk management settings in config/config.yaml")


def main():
    """Main setup function."""
    print("🚀 Crypto Trading System Setup")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Setup environment
    setup_environment()
    
    # Install requirements
    if not install_requirements():
        print("\n⚠️  Requirements installation failed.")
        print("You can try installing manually with:")
        print("pip install -r requirements.txt")
        return
    
    # Display next steps
    display_next_steps()


if __name__ == "__main__":
    main()
