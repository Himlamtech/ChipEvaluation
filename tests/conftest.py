"""
Test Configuration
=================

Pytest configuration and shared fixtures for the test suite.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil


@pytest.fixture
def sample_data():
    """Provide sample data for testing."""
    return pd.DataFrame({
        'Dữ Liệu ': [
            'Cổng thông tin PTIT',
            'Thông tin liên hệ',
            'Đào tạo và học tập',
            'Hỗ trợ sinh viên'
        ],
        'Câu Trả Lời': [
            'https://ptit.edu.vn',
            'Điện thoại: 024.37562186',
            'Các ngành học tại PTIT',
            'Phòng Công tác sinh viên'
        ],
        'Nhãn ': [
            'Liên hệ và truyền thông',
            'Liên hệ và truyền thông', 
            'Học tập và đào tạo',
            'Hành chính và dịch vụ sinh viên'
        ]
    })


@pytest.fixture
def sample_texts():
    """Provide sample Vietnamese texts for testing."""
    return np.array([
        "Đây là văn bản tiếng Việt đầu tiên",
        "Văn bản thứ hai có nội dung khác",
        "Văn bản cuối cùng trong danh sách"
    ])


@pytest.fixture
def sample_labels():
    """Provide sample labels for testing."""
    return np.array([0, 1, 0])


@pytest.fixture
def temp_dir():
    """Provide temporary directory for testing."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_config():
    """Provide mock configuration for testing."""
    from unittest.mock import MagicMock
    
    config = MagicMock()
    config.TEST_SIZE = 0.3
    config.RANDOM_STATE = 42
    config.CV_FOLDS = 5
    config.TEXT_COLUMNS = ['Dữ Liệu ', 'Câu Trả Lời']
    config.LABEL_COLUMN = 'Nhãn '
    
    return config
