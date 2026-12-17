// Minimal Go crypto/tls client with default settings (Go 1.24: X25519MLKEM768 enabled by default).
// Usage: goclient HOST:PORT SERVERNAME
package main

import (
	"crypto/tls"
	"fmt"
	"os"
)

func main() {
	c, err := tls.Dial("tcp", os.Args[1], &tls.Config{ServerName: os.Args[2], InsecureSkipVerify: true})
	if err != nil {
		fmt.Println(`{"outcome":"Failure"}`)
		return
	}
	st := c.ConnectionState()
	fmt.Printf("{\"outcome\":\"Success\",\"version\":%d}\n", st.Version)
	c.Close()
}
