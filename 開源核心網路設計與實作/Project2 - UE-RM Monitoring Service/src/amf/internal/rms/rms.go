package rms

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/free5gc/amf/internal/context"
	"github.com/free5gc/amf/internal/sbi"
	"github.com/free5gc/util/fsm"
)

type UeRMNotif struct {
	SubId     string `json:"subId"`
	UeId      string `json:"ueId"`
	PrevState string `json:"from"`
	CurrState string `json:"to"`
}

type CustomizedRMS struct {
	// implement your customized RMS fields here
	storage *sbi.SubscriptionStorage
}

func NewRMS(
// implement your customized RMS initialization here
) fsm.RMS {
	return &CustomizedRMS{
		storage: sbi.GetRMSStorage(),
	}
}

func (rms *CustomizedRMS) HandleEvent(state *fsm.State, event fsm.EventType, args fsm.ArgsType, trans fsm.Transition) {

	amfUe := args["AMF Ue"].(*context.AmfUe).Supi
	subscription := rms.storage.GetSubscriptionsByUeId(amfUe)
	// fmt.Printf("Subscriptions for UE %s: %+v\n", amfUe, subscription)

	go NotifyRMSOnGmmTransition(subscription, string(trans.From), string(trans.To))
}

func NotifyRMSOnGmmTransition(subscription []sbi.Subscription, prevState string, currState string) {
	for _, sub := range subscription {
		// fmt.Printf("Notify subscription: %+v\n", sub)
		notifyUri := sub.NotifyUri
		// fmt.Printf("Sending notification to %s\n", notifyUri)
		notification := UeRMNotif{
			SubId:     sub.SubId,
			UeId:      sub.UeId,
			PrevState: prevState,
			CurrState: currState,
		}
		jsonData, err := json.Marshal(notification)
		// fmt.Printf("%s", jsonData)
		if err != nil {
			fmt.Printf("Error marshalling JSON: %v\n", err)
			return
		}
		// Uncomment the following lines to actually send the HTTP POST request
		resp, err := http.DefaultClient.Post(notifyUri, "application/json", bytes.NewBuffer(jsonData))
		if err != nil {
			fmt.Printf("Error sending notification: %v\n", err)
			continue
		}
		resp.Body.Close()
	}
}
