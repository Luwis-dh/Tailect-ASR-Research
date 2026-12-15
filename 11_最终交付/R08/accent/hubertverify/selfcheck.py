"""Local negative controls for compare.py. In-memory synthetic records, no network or model access."""
import hashlib,struct,unittest
from compare import compare

def example(raw):
    h=hashlib.sha256(struct.pack('<e',0.)).hexdigest()
    d='torch.float16'
    return dict(items={'opaque.conv.weight_g':[[1],raw,d,1,h]},canonical='a'*64,numel=1,
                config=dict(hidden_size=1,torch_dtype=raw),lock={'preprocessor_config.json':[3,'f'*64]})

class Checks(unittest.TestCase):
    def setUp(self):
        self.full=example('torch.float32')
        self.half=example('torch.float16')
    def check(self):
        return compare(self.full,self.half)
    def test_same(self):
        self.assertTrue(self.check()['exact_fp16_conversion'])
    def test_sign_zero(self):
        self.half['items']['opaque.conv.weight_g'][-1]=hashlib.sha256(struct.pack('<e',-0.)).hexdigest()
        self.assertFalse(self.check()['exact_fp16_conversion'])
        self.assertEqual(self.check()['value_mismatches'],['opaque.conv.weight_g'])
    def test_reshape(self):
        self.half['items']['opaque.conv.weight_g'][0]=[1,1]
        self.assertFalse(self.check()['exact_fp16_conversion'])
        self.assertIn('opaque.conv.weight_g',self.check()['shape_mismatches'])
    def test_only_names(self):
        self.half['items']['opaque.conv.parametrizations.weight.original0']=self.half['items'].pop('opaque.conv.weight_g')
        self.assertFalse(self.check()['exact_fp16_conversion'])
        self.assertEqual(self.check()['explicit_renames'],{'opaque.conv.weight_g':'opaque.conv.parametrizations.weight.original0'})
    def test_metadata(self):
        self.half['config']['hidden_size']=2
        self.assertTrue(self.check()['exact_fp16_conversion'])
        self.assertFalse(self.check()['configuration_except_origin_dtype_and_version_equal'])
    def test_dtype(self):
        self.half['items']['opaque.conv.weight_g'][1:3]=['torch.bfloat16','torch.bfloat16']
        self.assertFalse(self.check()['exact_fp16_conversion'])
        self.assertIn('opaque.conv.weight_g',self.check()['dtype_mismatches'])
if __name__=='__main__':
    unittest.main(verbosity=2)
