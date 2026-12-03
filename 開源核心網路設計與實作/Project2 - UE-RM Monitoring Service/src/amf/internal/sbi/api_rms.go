package sbi

import (
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
)

type Subscription struct {
	SubId     string `json:"subId"`
	UeId      string `json:"ueId" binding:"required"`
	NotifyUri string `json:"notifyUri" binding:"required"`
}

type UESubscription struct {
	UeId      string
	NotifyUri string
}

type UeToSubscription struct {
	SubId     string
	NotifyUri string
}

type SubscriptionStorage struct {
	subIdtoSubMap map[string]UESubscription
	ueToSubMap    map[string]map[UeToSubscription]struct{}
	mutex         sync.RWMutex
}

// singleton pattern
var (
	instance *SubscriptionStorage
	once     sync.Once
)

func GetRMSStorage() *SubscriptionStorage {
	once.Do(func() {
		instance = &SubscriptionStorage{
			subIdtoSubMap: make(map[string]UESubscription),
			ueToSubMap:    make(map[string]map[UeToSubscription]struct{}),
		}
	})
	return instance
}

// C
func (storage *SubscriptionStorage) CreateSubscription(subscription Subscription) {
	storage.mutex.Lock()
	defer storage.mutex.Unlock()

	storage.subIdtoSubMap[subscription.SubId] = UESubscription{
		UeId:      subscription.UeId,
		NotifyUri: subscription.NotifyUri,
	}

	if _, ok := storage.ueToSubMap[subscription.UeId]; !ok {
		storage.ueToSubMap[subscription.UeId] = make(map[UeToSubscription]struct{})
	}

	storage.ueToSubMap[subscription.UeId][UeToSubscription{
		SubId:     subscription.SubId,
		NotifyUri: subscription.NotifyUri,
	}] = struct{}{}
}

// R
func (storage *SubscriptionStorage) ReadSubscriptions() []Subscription {
	storage.mutex.RLock()
	defer storage.mutex.RUnlock()

	subscriptions := make([]Subscription, 0, len(storage.subIdtoSubMap))
	for subId, ueSubscription := range storage.subIdtoSubMap {
		subscriptions = append(subscriptions, Subscription{
			SubId:     subId,
			UeId:      ueSubscription.UeId,
			NotifyUri: ueSubscription.NotifyUri,
		})
		// fmt.Printf("Id: %s\n", subId)
	}
	// fmt.Printf("Total subscriptions: %d\n", len(subscriptions))
	return subscriptions
}

// U
func (storage *SubscriptionStorage) UpdateSubscription(subscription Subscription) {
	storage.mutex.Lock()
	defer storage.mutex.Unlock()

	// check if subscription exists
	if oldSub, exists := storage.subIdtoSubMap[subscription.SubId]; exists {
		// remove old entry from ueToSubMap
		if oldSet, ok := storage.ueToSubMap[oldSub.UeId]; ok {
			delete(oldSet, UeToSubscription{
				SubId:     subscription.SubId,
				NotifyUri: oldSub.NotifyUri,
			})
			// clean up empty set
			if len(oldSet) == 0 {
				delete(storage.ueToSubMap, oldSub.UeId)
			}
		}
		// add new entry to ueToSubMap
		if _, ok := storage.ueToSubMap[subscription.UeId]; !ok {
			storage.ueToSubMap[subscription.UeId] = make(map[UeToSubscription]struct{})
		}
		storage.ueToSubMap[subscription.UeId][UeToSubscription{
			SubId:     subscription.SubId,
			NotifyUri: subscription.NotifyUri,
		}] = struct{}{}
	}

	// update subIdtoSubMap
	storage.subIdtoSubMap[subscription.SubId] = UESubscription{
		UeId:      subscription.UeId,
		NotifyUri: subscription.NotifyUri,
	}

}

func (storage *SubscriptionStorage) CheckSubscription(subId string) bool {
	storage.mutex.RLock()
	defer storage.mutex.RUnlock()

	_, exists := storage.subIdtoSubMap[subId]
	return exists
}

// D
func (storage *SubscriptionStorage) DeleteSubscription(subId string) bool {
	storage.mutex.Lock()
	defer storage.mutex.Unlock()

	if sub, exists := storage.subIdtoSubMap[subId]; exists {
		delete(storage.subIdtoSubMap, subId)

		// also remove from ueToSubMap
		if subSet, ok := storage.ueToSubMap[sub.UeId]; ok {
			delete(subSet, UeToSubscription{
				SubId:     subId,
				NotifyUri: sub.NotifyUri,
			})
			// clean up empty set
			if len(subSet) == 0 {
				delete(storage.ueToSubMap, sub.UeId)
			}
		}

		return true
	}
	return false
}

func (storage *SubscriptionStorage) GetSubscriptionsByUeId(ueId string) []Subscription {
	storage.mutex.RLock()
	defer storage.mutex.RUnlock()

	if subSet, exists := storage.ueToSubMap[ueId]; exists {
		subscriptions := make([]Subscription, 0, len(subSet))
		for sub := range subSet {
			subscriptions = append(subscriptions, Subscription{
				SubId:     sub.SubId,
				UeId:      ueId,
				NotifyUri: sub.NotifyUri,
			})
		}
		return subscriptions
	}
	return nil
}

func (s *Server) getRMSRoutes() []Route {
	return []Route{
		{
			Name:    "root",
			Method:  http.MethodGet,
			Pattern: "/",
			APIFunc: func(c *gin.Context) {
				c.String(http.StatusOK, "Hello World!")
			},
		},
		// add more Route based on provided spec
		{
			Name:    "ListSubscription",
			Method:  http.MethodGet,
			Pattern: "/subscriptions",
			APIFunc: s.HTTPGetRMSSubscriptions,
		},
		{
			Name:    "AddSubscription",
			Method:  http.MethodPost,
			Pattern: "/subscriptions",
			APIFunc: s.HTTPAddRMSSubscription,
		},
		{
			Name:    "UpdateSubscription",
			Method:  http.MethodPut,
			Pattern: "/subscriptions/:subscriptionId",
			APIFunc: s.HTTPUpdateRMSSubscription,
		},
		{
			Name:    "RemoveSubscription",
			Method:  http.MethodDelete,
			Pattern: "/subscriptions/:subscriptionId",
			APIFunc: s.HTTPDeleteRMSSubscription,
		},
	}
}

func (s *Server) HTTPGetRMSSubscriptions(c *gin.Context) {
	storage := GetRMSStorage()
	subscriptions := storage.ReadSubscriptions()

	c.JSON(http.StatusOK, gin.H{"subscriptions": subscriptions})
}

func (s *Server) HTTPAddRMSSubscription(c *gin.Context) {
	var subscription Subscription

	if err := c.ShouldBindJSON(&subscription); err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": err.Error()})
		return
	}

	// generate subId if not provided
	subscription.SubId = generateSubId()

	storage := GetRMSStorage()
	storage.CreateSubscription(subscription)
	c.JSON(http.StatusCreated, subscription)
}

func (s *Server) HTTPUpdateRMSSubscription(c *gin.Context) {
	subscriptionId := c.Param("subscriptionId")

	var subscription Subscription
	if err := c.ShouldBindJSON(&subscription); err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": err.Error()})
		return
	}

	// use the subscriptionId from URL path
	subscription.SubId = subscriptionId

	storage := GetRMSStorage()
	exist := storage.CheckSubscription(subscriptionId)
	storage.UpdateSubscription(subscription)
	if !exist {
		c.JSON(http.StatusCreated, subscription)
		return
	}
	c.JSON(http.StatusOK, subscription)
}

func (s *Server) HTTPDeleteRMSSubscription(c *gin.Context) {
	subscriptionId := c.Param("subscriptionId")

	storage := GetRMSStorage()
	deleted := storage.DeleteSubscription(subscriptionId)

	if deleted {
		c.JSON(http.StatusNoContent, nil)
	} else {
		c.JSON(http.StatusNotFound, gin.H{"error": "Subscription not found"})
	}
}

func generateSubId() string {
	return fmt.Sprintf("sub-%d", time.Now().UnixNano())
}
