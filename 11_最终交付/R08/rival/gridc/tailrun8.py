"""Supply a missing import while retaining the frozen scoring protocol byte for byte."""
from sklearn.metrics import average_precision_score
import tail8
if __name__=='__main__':
    assert tail8.digest(tail8.HERE/tail8.PLAN)=='1422dbd015a88beeeaab03ce0514a29e5086880c9d079f0d8c1a4a6459519044'
    tail8.average_precision_score=average_precision_score
    tail8.main()
