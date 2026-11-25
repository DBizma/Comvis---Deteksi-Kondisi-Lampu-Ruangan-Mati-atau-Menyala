for a in mnv2 effb0 densenet121 resnet50 convnext_tiny; do for i in B C4; do python bandingkan.py $a $i 2>&1 | grep "^{\|SELESAI\|Error\|error"; done; done; echo SEMUA_SELESAI
