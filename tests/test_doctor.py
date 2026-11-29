import unittest
from unittest.mock import patch
from cud4all.doctor import inventory

class DoctorTests(unittest.TestCase):
    @patch('cud4all.doctor.platform.system', return_value='Windows')
    @patch('cud4all.doctor.run_command', return_value='{"Name":"AMD Radeon RX 7600","DriverVersion":"test"}')
    def test_windows_single(self, command, system):
        report = inventory()
        self.assertEqual(report['gpus'][0]['name'], 'AMD Radeon RX 7600')
        self.assertEqual(report['gpu_compute'], 'not_tested')
    @patch('cud4all.doctor.platform.system', return_value='Windows')
    @patch('cud4all.doctor.run_command', return_value=None)
    def test_failure(self, command, system):
        self.assertEqual(inventory()['gpu_inventory_status'], 'unavailable')
    @patch('cud4all.doctor.platform.system', return_value='Linux')
    @patch('cud4all.doctor.platform.release', return_value='microsoft-standard-WSL2')
    def test_wsl(self, release, system):
        self.assertTrue(inventory()['wsl'])
        self.assertEqual(inventory()['gpu_compute'], 'not_tested')
