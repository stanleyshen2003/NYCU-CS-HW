rule EICAR_Test_File
{
    meta:
        description = "EICAR antivirus test file"
        author = "sentinel-scanner test fixture"
    strings:
        $eicar = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    condition:
        $eicar
}

rule Sample_Hello_String
{
    meta:
        description = "Test fixture rule that matches the ASCII word 'hello'"
    strings:
        $h = "hello"
    condition:
        $h
}
